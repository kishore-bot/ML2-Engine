//! Pure-Rust llama.cpp-compatible GBNF grammar parser and incremental
//! byte-level matcher with UTF-8 code-point decoding on the fly.

use crate::Error;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

const MAX_GRAMMAR_BYTES: usize = 64 * 1024;
const MAX_RULES: usize = 512;
const MAX_QUANTIFIER: usize = 4096;
const MAX_PARSE_DEPTH: usize = 64;
const MAX_OPS: usize = 131_072;
const MAX_STATES: usize = 4096;
const MAX_STACK_DEPTH: usize = 256;

#[derive(Clone, Debug, PartialEq, Eq)]
struct CharClass {
    negated: bool,
    /// Sorted, non-overlapping inclusive ranges.
    ranges: Vec<(char, char)>,
}

impl CharClass {
    fn from_ranges(negated: bool, mut ranges: Vec<(char, char)>) -> Self {
        ranges.sort_unstable_by_key(|&(lo, hi)| (lo, hi));
        let mut merged: Vec<(char, char)> = Vec::with_capacity(ranges.len());
        for (lo, hi) in ranges {
            if let Some(last) = merged.last_mut() {
                let adj = u32::from(last.1).saturating_add(1);
                if u32::from(lo) <= adj {
                    if hi > last.1 {
                        last.1 = hi;
                    }
                    continue;
                }
            }
            merged.push((lo, hi));
        }
        Self {
            negated,
            ranges: merged,
        }
    }

    #[inline]
    fn matches(&self, ch: char) -> bool {
        let hit = self.ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
        if self.negated { !hit } else { hit }
    }

    /// True if there exists at least one valid Unicode scalar value in `[lo, hi]`
    /// (inclusive, with no surrogates in caller's range) accepted by this class.
    fn matches_any_in_range(&self, lo: u32, hi: u32) -> bool {
        if lo > hi {
            return false;
        }
        if !self.negated {
            return self
                .ranges
                .iter()
                .any(|&(r_lo, r_hi)| u32::from(r_hi) >= lo && u32::from(r_lo) <= hi);
        }
        // Negated: check whether merged positive ranges completely cover [lo, hi].
        let mut cursor = lo;
        for &(r_lo, r_hi) in &self.ranges {
            let a = u32::from(r_lo);
            let b = u32::from(r_hi);
            if b < cursor {
                continue;
            }
            if a > cursor {
                return true;
            }
            if b >= hi {
                return false;
            }
            cursor = b + 1;
        }
        cursor <= hi
    }
}

#[derive(Clone, Debug)]
enum Ast {
    Literal(String),
    Class(CharClass),
    Ref(String),
    Seq(Vec<Ast>),
    Alt(Vec<Ast>),
    Repeat {
        inner: Box<Ast>,
        min: usize,
        /// `None` means unbounded (`*`, `+`, `{m,}`).
        max: Option<usize>,
    },
}

struct Parser<'a> {
    src: &'a [u8],
    pos: usize,
}

impl<'a> Parser<'a> {
    fn new(src: &'a str) -> Self {
        Self {
            src: src.as_bytes(),
            pos: 0,
        }
    }

    fn peek(&self) -> Option<u8> {
        self.src.get(self.pos).copied()
    }

    fn skip_hws(&mut self) {
        while let Some(b) = self.peek() {
            if b == b' ' || b == b'\t' || b == b'\r' {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn skip_ws_and_comments(&mut self) {
        loop {
            match self.peek() {
                Some(b' ' | b'\t' | b'\r' | b'\n') => self.pos += 1,
                Some(b'#') => {
                    while let Some(b) = self.peek() {
                        self.pos += 1;
                        if b == b'\n' {
                            break;
                        }
                    }
                }
                _ => break,
            }
        }
    }

    fn is_rule_name_start(b: u8) -> bool {
        b.is_ascii_alphanumeric() || b == b'_'
    }

    fn is_rule_name_cont(b: u8) -> bool {
        Self::is_rule_name_start(b) || b == b'-'
    }

    fn parse_rule_name(&mut self) -> Result<String, Error> {
        let start = self.pos;
        match self.peek() {
            Some(b) if Self::is_rule_name_start(b) => self.pos += 1,
            _ => return Err(Error::Invalid("expected rule name")),
        }
        while let Some(b) = self.peek() {
            if Self::is_rule_name_cont(b) {
                self.pos += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.src[start..self.pos])
            .map(str::to_owned)
            .map_err(|_| Error::Invalid("invalid UTF-8 in rule name"))
    }

    /// True if the current position starts a new `rule-name ::= ...` definition.
    fn starts_rule_def(&self) -> bool {
        let mut p = self.pos;
        if !matches!(self.src.get(p).copied(), Some(b) if Self::is_rule_name_start(b)) {
            return false;
        }
        p += 1;
        while matches!(self.src.get(p).copied(), Some(b) if Self::is_rule_name_cont(b)) {
            p += 1;
        }
        while matches!(self.src.get(p).copied(), Some(b' ' | b'\t' | b'\r')) {
            p += 1;
        }
        self.src.get(p..p + 3) == Some(b"::=")
    }

    fn expect_bytes(&mut self, lit: &[u8], msg: &'static str) -> Result<(), Error> {
        if self.src.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(())
        } else {
            Err(Error::Invalid(msg))
        }
    }

    fn parse_grammar(&mut self) -> Result<Vec<(String, Ast)>, Error> {
        let mut rules = Vec::new();
        let mut seen = HashSet::new();
        self.skip_ws_and_comments();
        while self.pos < self.src.len() {
            if rules.len() >= MAX_RULES {
                return Err(Error::Invalid("grammar exceeds maximum rule count"));
            }
            let name = self.parse_rule_name()?;
            if !seen.insert(name.clone()) {
                return Err(Error::Invalid("duplicate grammar rule"));
            }
            self.skip_hws();
            self.expect_bytes(b"::=", "expected '::=' after rule name")?;
            self.skip_ws_and_comments();
            let expr = self.parse_alt(0, false)?;
            rules.push((name, expr));
            self.skip_ws_and_comments();
        }
        Ok(rules)
    }

    fn parse_alt(&mut self, depth: usize, in_group: bool) -> Result<Ast, Error> {
        if depth > MAX_PARSE_DEPTH {
            return Err(Error::Invalid("grammar nesting exceeds maximum depth"));
        }
        let mut alts = Vec::new();
        alts.push(self.parse_seq(depth, in_group)?);
        loop {
            let saved = self.pos;
            self.skip_ws_and_comments();
            if self.peek() == Some(b'|') {
                self.pos += 1;
                self.skip_ws_and_comments();
                alts.push(self.parse_seq(depth, in_group)?);
            } else {
                self.pos = saved;
                break;
            }
        }
        if alts.len() == 1 {
            Ok(alts.pop().unwrap())
        } else {
            Ok(Ast::Alt(alts))
        }
    }

    fn parse_seq(&mut self, depth: usize, in_group: bool) -> Result<Ast, Error> {
        let mut items = Vec::new();
        loop {
            let saved = self.pos;
            self.skip_ws_and_comments();
            match self.peek() {
                None => {
                    self.pos = saved;
                    break;
                }
                Some(b'|') => {
                    self.pos = saved;
                    break;
                }
                Some(b')') if in_group => {
                    self.pos = saved;
                    break;
                }
                Some(b')') => {
                    return Err(Error::Invalid("unmatched ')' in grammar"));
                }
                _ => {}
            }
            if !in_group && self.starts_rule_def() {
                self.pos = saved;
                break;
            }
            let atom = self.parse_atom(depth)?;
            let item = self.parse_quantifier(atom)?;
            items.push(item);
        }
        match items.len() {
            0 => Ok(Ast::Literal(String::new())),
            1 => Ok(items.pop().unwrap()),
            _ => Ok(Ast::Seq(items)),
        }
    }

    fn parse_atom(&mut self, depth: usize) -> Result<Ast, Error> {
        match self.peek() {
            Some(b'"') => Ok(Ast::Literal(self.parse_string()?)),
            Some(b'[') => Ok(Ast::Class(self.parse_class()?)),
            Some(b'.') => {
                self.pos += 1;
                Ok(Ast::Class(CharClass {
                    negated: true,
                    ranges: Vec::new(),
                }))
            }
            Some(b'(') => {
                self.pos += 1;
                self.skip_ws_and_comments();
                let inner = self.parse_alt(depth + 1, true)?;
                self.skip_ws_and_comments();
                self.expect_bytes(b")", "expected ')' in grammar")?;
                Ok(inner)
            }
            Some(b) if Self::is_rule_name_start(b) => Ok(Ast::Ref(self.parse_rule_name()?)),
            _ => Err(Error::Invalid("unexpected token in grammar expression")),
        }
    }

    fn parse_quantifier(&mut self, atom: Ast) -> Result<Ast, Error> {
        let end = self.pos;
        self.skip_hws();
        let (min, max) = match self.peek() {
            Some(b'?') => {
                self.pos += 1;
                (0, Some(1))
            }
            Some(b'*') => {
                self.pos += 1;
                (0, None)
            }
            Some(b'+') => {
                self.pos += 1;
                (1, None)
            }
            Some(b'{') => self.parse_brace_quantifier()?,
            _ => {
                self.pos = end;
                return Ok(atom);
            }
        };
        Ok(Ast::Repeat {
            inner: Box::new(atom),
            min,
            max,
        })
    }

    fn parse_uint(&mut self) -> Result<usize, Error> {
        let start = self.pos;
        while let Some(b) = self.peek() {
            if b.is_ascii_digit() {
                self.pos += 1;
            } else {
                break;
            }
        }
        if self.pos == start {
            return Err(Error::Invalid("expected integer in quantifier"));
        }
        let s = std::str::from_utf8(&self.src[start..self.pos])
            .map_err(|_| Error::Invalid("invalid integer in quantifier"))?;
        let val = s
            .parse::<usize>()
            .map_err(|_| Error::Invalid("quantifier bound overflow"))?;
        if val > MAX_QUANTIFIER {
            return Err(Error::Invalid("quantifier bound exceeds maximum"));
        }
        Ok(val)
    }

    fn parse_brace_quantifier(&mut self) -> Result<(usize, Option<usize>), Error> {
        self.pos += 1; // consume '{'
        self.skip_hws();
        let min = self.parse_uint()?;
        self.skip_hws();
        match self.peek() {
            Some(b'}') => {
                self.pos += 1;
                Ok((min, Some(min)))
            }
            Some(b',') => {
                self.pos += 1;
                self.skip_hws();
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    Ok((min, None))
                } else {
                    let max = self.parse_uint()?;
                    self.skip_hws();
                    self.expect_bytes(b"}", "expected '}' in quantifier")?;
                    if min > max {
                        return Err(Error::Invalid("quantifier min exceeds max"));
                    }
                    Ok((min, Some(max)))
                }
            }
            _ => Err(Error::Invalid("malformed quantifier")),
        }
    }

    fn next_char(&mut self) -> Result<char, Error> {
        let rest = std::str::from_utf8(&self.src[self.pos..])
            .map_err(|_| Error::Invalid("invalid UTF-8 in grammar"))?;
        let ch = rest
            .chars()
            .next()
            .ok_or(Error::Invalid("unexpected end of grammar"))?;
        self.pos += ch.len_utf8();
        Ok(ch)
    }

    fn parse_hex(&mut self, digits: usize) -> Result<u32, Error> {
        let mut val = 0u32;
        for _ in 0..digits {
            let b = self
                .peek()
                .ok_or(Error::Invalid("truncated hex escape in grammar"))?;
            self.pos += 1;
            let d = match b {
                b'0'..=b'9' => u32::from(b - b'0'),
                b'a'..=b'f' => u32::from(b - b'a' + 10),
                b'A'..=b'F' => u32::from(b - b'A' + 10),
                _ => return Err(Error::Invalid("invalid hex escape digit")),
            };
            val = (val << 4) | d;
        }
        Ok(val)
    }

    fn parse_escape(&mut self, in_class: bool) -> Result<char, Error> {
        let b = self
            .peek()
            .ok_or(Error::Invalid("truncated escape sequence"))?;
        self.pos += 1;
        match b {
            b'n' => Ok('\n'),
            b'r' => Ok('\r'),
            b't' => Ok('\t'),
            b'b' => Ok('\x08'),
            b'f' => Ok('\x0C'),
            b'"' => Ok('"'),
            b'\'' => Ok('\''),
            b'/' => Ok('/'),
            b'\\' => Ok('\\'),
            b'[' => Ok('['),
            b']' => Ok(']'),
            b'-' if in_class => Ok('-'),
            b'x' => {
                let v = self.parse_hex(2)?;
                char::from_u32(v).ok_or(Error::Invalid("invalid \\x escape"))
            }
            b'u' => {
                let v = self.parse_hex(4)?;
                char::from_u32(v).ok_or(Error::Invalid("invalid \\u escape"))
            }
            b'U' => {
                let v = self.parse_hex(8)?;
                char::from_u32(v).ok_or(Error::Invalid("invalid \\U escape"))
            }
            _ => Err(Error::Invalid("unsupported escape sequence in grammar")),
        }
    }

    fn parse_string(&mut self) -> Result<String, Error> {
        self.pos += 1; // consume opening '"'
        let mut out = String::new();
        loop {
            match self.peek() {
                None => return Err(Error::Invalid("unterminated string literal")),
                Some(b'"') => {
                    self.pos += 1;
                    return Ok(out);
                }
                Some(b'\\') => {
                    self.pos += 1;
                    out.push(self.parse_escape(false)?);
                }
                Some(_) => {
                    out.push(self.next_char()?);
                }
            }
        }
    }

    fn parse_class_char(&mut self) -> Result<char, Error> {
        match self.peek() {
            Some(b'\\') => {
                self.pos += 1;
                self.parse_escape(true)
            }
            Some(_) => self.next_char(),
            None => Err(Error::Invalid("unterminated character class")),
        }
    }

    fn parse_class(&mut self) -> Result<CharClass, Error> {
        self.pos += 1; // consume '['
        let negated = if self.peek() == Some(b'^') {
            self.pos += 1;
            true
        } else {
            false
        };
        let mut ranges = Vec::new();
        loop {
            match self.peek() {
                None => return Err(Error::Invalid("unterminated character class")),
                Some(b']') => {
                    self.pos += 1;
                    break;
                }
                _ => {
                    let start = self.parse_class_char()?;
                    if self.peek() == Some(b'-') {
                        self.pos += 1;
                        if self.peek() == Some(b']') {
                            // Trailing '-' is literal.
                            ranges.push((start, start));
                            ranges.push(('-', '-'));
                        } else if self.peek().is_none() {
                            return Err(Error::Invalid("unterminated character class"));
                        } else {
                            let end = self.parse_class_char()?;
                            if start > end {
                                return Err(Error::Invalid("reversed character class range"));
                            }
                            ranges.push((start, end));
                        }
                    } else {
                        ranges.push((start, start));
                    }
                }
            }
        }
        if ranges.is_empty() {
            return Err(Error::Invalid("empty character class"));
        }
        Ok(CharClass::from_ranges(negated, ranges))
    }
}

#[derive(Clone, Debug)]
enum Op {
    Char(char),
    Class(CharClass),
    Call(usize),
    Split(usize, usize),
    Jump(usize),
    Return,
}

#[derive(Debug)]
struct CompiledGrammar {
    ops: Vec<Op>,
    rule_entry: Vec<usize>,
    root: usize,
}

fn ast_nullable(ast: &Ast, nullable: &[bool], index: &HashMap<String, usize>) -> bool {
    match ast {
        Ast::Literal(s) => s.is_empty(),
        Ast::Class(_) => false,
        Ast::Ref(name) => index.get(name).is_some_and(|&id| nullable[id]),
        Ast::Seq(items) => items.iter().all(|a| ast_nullable(a, nullable, index)),
        Ast::Alt(alts) => alts.iter().any(|a| ast_nullable(a, nullable, index)),
        Ast::Repeat { inner, min, .. } => *min == 0 || ast_nullable(inner, nullable, index),
    }
}

fn collect_left_edges(
    ast: &Ast,
    nullable: &[bool],
    index: &HashMap<String, usize>,
    out: &mut Vec<usize>,
) {
    match ast {
        Ast::Literal(_) | Ast::Class(_) => {}
        Ast::Ref(name) => {
            if let Some(&id) = index.get(name) {
                out.push(id);
            }
        }
        Ast::Seq(items) => {
            for item in items {
                collect_left_edges(item, nullable, index, out);
                if !ast_nullable(item, nullable, index) {
                    break;
                }
            }
        }
        Ast::Alt(alts) => {
            for alt in alts {
                collect_left_edges(alt, nullable, index, out);
            }
        }
        Ast::Repeat { inner, max, .. } => {
            if *max != Some(0) {
                collect_left_edges(inner, nullable, index, out);
            }
        }
    }
}

fn check_undefined_refs(ast: &Ast, index: &HashMap<String, usize>) -> Result<(), Error> {
    match ast {
        Ast::Literal(_) | Ast::Class(_) => Ok(()),
        Ast::Ref(name) => {
            if index.contains_key(name) {
                Ok(())
            } else {
                Err(Error::Invalid("undefined grammar rule reference"))
            }
        }
        Ast::Seq(items) | Ast::Alt(items) => {
            for item in items {
                check_undefined_refs(item, index)?;
            }
            Ok(())
        }
        Ast::Repeat { inner, .. } => check_undefined_refs(inner, index),
    }
}

fn has_cycle(node: usize, adj: &[Vec<usize>], color: &mut [u8]) -> bool {
    color[node] = 1; // visiting
    for &next in &adj[node] {
        let c = color[next];
        if c == 1 || (c == 0 && has_cycle(next, adj, color)) {
            return true;
        }
    }
    color[node] = 2; // visited
    false
}

struct Compiler {
    ops: Vec<Op>,
    rule_entry: Vec<usize>,
    rule_index: HashMap<String, usize>,
    pending_helpers: Vec<(usize, Ast)>,
}

impl Compiler {
    fn emit(&mut self, op: Op) -> Result<usize, Error> {
        if self.ops.len() >= MAX_OPS {
            return Err(Error::Invalid("compiled grammar exceeds maximum size"));
        }
        let pc = self.ops.len();
        self.ops.push(op);
        Ok(pc)
    }

    fn alloc_helper(&mut self, ast: Ast) -> Result<usize, Error> {
        let id = self.rule_entry.len();
        self.rule_entry.push(0);
        self.pending_helpers.push((id, ast));
        Ok(id)
    }

    fn compile_ast(&mut self, ast: &Ast) -> Result<(), Error> {
        match ast {
            Ast::Literal(s) => {
                for ch in s.chars() {
                    self.emit(Op::Char(ch))?;
                }
                Ok(())
            }
            Ast::Class(cc) => {
                self.emit(Op::Class(cc.clone()))?;
                Ok(())
            }
            Ast::Ref(name) => {
                let &id = self
                    .rule_index
                    .get(name)
                    .ok_or(Error::Invalid("undefined grammar rule reference"))?;
                self.emit(Op::Call(id))?;
                Ok(())
            }
            Ast::Seq(items) => {
                for item in items {
                    self.compile_ast(item)?;
                }
                Ok(())
            }
            Ast::Alt(alts) => {
                if alts.is_empty() {
                    return Ok(());
                }
                if alts.len() == 1 {
                    return self.compile_ast(&alts[0]);
                }
                let mut end_jumps = Vec::with_capacity(alts.len() - 1);
                for (i, alt) in alts.iter().enumerate() {
                    if i + 1 < alts.len() {
                        let split_pc = self.emit(Op::Split(0, 0))?;
                        let arm_start = self.ops.len();
                        self.compile_ast(alt)?;
                        let jmp_pc = self.emit(Op::Jump(0))?;
                        end_jumps.push(jmp_pc);
                        let next_arm = self.ops.len();
                        self.ops[split_pc] = Op::Split(arm_start, next_arm);
                    } else {
                        self.compile_ast(alt)?;
                    }
                }
                let after = self.ops.len();
                for jmp_pc in end_jumps {
                    self.ops[jmp_pc] = Op::Jump(after);
                }
                Ok(())
            }
            Ast::Repeat { inner, min, max } => {
                let is_simple = matches!(inner.as_ref(), Ast::Class(_) | Ast::Ref(_))
                    || matches!(inner.as_ref(), Ast::Literal(s) if s.chars().count() <= 1);
                let use_helper = !is_simple && (*min > 1 || max.is_none_or(|m| m > *min + 1));
                let helper_id = if use_helper {
                    Some(self.alloc_helper(inner.as_ref().clone())?)
                } else {
                    None
                };

                let emit_unit = |this: &mut Self| -> Result<(), Error> {
                    if let Some(id) = helper_id {
                        this.emit(Op::Call(id))?;
                        Ok(())
                    } else {
                        this.compile_ast(inner)
                    }
                };

                for _ in 0..*min {
                    emit_unit(self)?;
                }
                match *max {
                    None => {
                        // Zero or more additional occurrences.
                        let loop_pc = self.emit(Op::Split(0, 0))?;
                        let body_start = self.ops.len();
                        emit_unit(self)?;
                        self.emit(Op::Jump(loop_pc))?;
                        let after = self.ops.len();
                        self.ops[loop_pc] = Op::Split(body_start, after);
                    }
                    Some(m) => {
                        let extra = m - *min;
                        if extra > 0 {
                            let mut exits = Vec::with_capacity(extra);
                            for _ in 0..extra {
                                let split_pc = self.emit(Op::Split(0, 0))?;
                                let body_start = self.ops.len();
                                emit_unit(self)?;
                                self.ops[split_pc] = Op::Split(body_start, usize::MAX);
                                exits.push(split_pc);
                            }
                            let after = self.ops.len();
                            for split_pc in exits {
                                if let Op::Split(a, _) = self.ops[split_pc] {
                                    self.ops[split_pc] = Op::Split(a, after);
                                }
                            }
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

/// A compiled GBNF grammar safe to share across states.
#[derive(Clone, Debug)]
pub struct Grammar {
    compiled: Arc<CompiledGrammar>,
}

impl Grammar {
    /// Parse and validate a GBNF grammar string. Requires a `root` rule.
    pub fn parse(src: &str) -> Result<Self, Error> {
        if src.len() > MAX_GRAMMAR_BYTES {
            return Err(Error::Invalid("grammar exceeds maximum byte size"));
        }
        let mut parser = Parser::new(src);
        let rules = parser.parse_grammar()?;
        if rules.is_empty() {
            return Err(Error::Invalid("grammar is empty"));
        }

        let mut rule_index = HashMap::with_capacity(rules.len());
        for (id, (name, _)) in rules.iter().enumerate() {
            rule_index.insert(name.clone(), id);
        }
        let root = *rule_index
            .get("root")
            .ok_or(Error::Invalid("grammar must define a 'root' rule"))?;

        for (_, ast) in &rules {
            check_undefined_refs(ast, &rule_index)?;
        }

        // Fixed-point nullability calculation.
        let n = rules.len();
        let mut nullable = vec![false; n];
        loop {
            let mut changed = false;
            for (id, (_, ast)) in rules.iter().enumerate() {
                if !nullable[id] && ast_nullable(ast, &nullable, &rule_index) {
                    nullable[id] = true;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }

        // Detect unguarded left recursion (direct or indirect).
        let mut adj = vec![Vec::new(); n];
        for (id, (_, ast)) in rules.iter().enumerate() {
            collect_left_edges(ast, &nullable, &rule_index, &mut adj[id]);
            adj[id].sort_unstable();
            adj[id].dedup();
        }
        let mut color = vec![0u8; n];
        for id in 0..n {
            if color[id] == 0 && has_cycle(id, &adj, &mut color) {
                return Err(Error::Invalid("grammar contains unguarded left recursion"));
            }
        }

        // Compile all rules and any synthetic repeat helpers.
        let mut compiler = Compiler {
            ops: Vec::new(),
            rule_entry: vec![0; n],
            rule_index,
            pending_helpers: Vec::new(),
        };
        for (id, (_, ast)) in rules.iter().enumerate() {
            compiler.rule_entry[id] = compiler.ops.len();
            compiler.compile_ast(ast)?;
            compiler.emit(Op::Return)?;
        }
        while let Some((helper_id, ast)) = compiler.pending_helpers.pop() {
            compiler.rule_entry[helper_id] = compiler.ops.len();
            compiler.compile_ast(&ast)?;
            compiler.emit(Op::Return)?;
        }

        Ok(Self {
            compiled: Arc::new(CompiledGrammar {
                ops: compiler.ops,
                rule_entry: compiler.rule_entry,
                root,
            }),
        })
    }
}

/// Incremental UTF-8 byte-level recognizer state for a [`Grammar`].
#[derive(Clone, Debug)]
pub struct GrammarState {
    grammar: Arc<CompiledGrammar>,
    /// Active PDA stacks whose top PC points at a consuming `Char` or `Class` op.
    stacks: Vec<Vec<u32>>,
    /// True when the empty stack (accepting completion of `root`) is reachable
    /// at the current code-point boundary.
    accept: bool,
    /// Incomplete UTF-8 prefix bytes (0..=3 valid bytes).
    partial: [u8; 3],
    partial_len: u8,
}

/// True if `pc` reaches `Op::Return` through a short chain of unconditional jumps.
fn is_tail_return(ops: &[Op], mut pc: usize) -> bool {
    for _ in 0..8 {
        match ops.get(pc) {
            Some(Op::Return) => return true,
            Some(Op::Jump(target)) => pc = *target,
            _ => return false,
        }
    }
    false
}

#[inline]
fn set_byte(mask: &mut [u64; 4], b: u8) {
    mask[(b >> 6) as usize] |= 1u64 << (b & 63);
}

#[inline]
fn set_byte_range(mask: &mut [u64; 4], lo: u8, hi: u8) {
    if lo > hi {
        return;
    }
    let w_lo = (lo >> 6) as usize;
    let w_hi = (hi >> 6) as usize;
    for (w, word) in mask.iter_mut().enumerate().take(w_hi + 1).skip(w_lo) {
        let start = if w == w_lo { u32::from(lo & 63) } else { 0 };
        let end = if w == w_hi { u32::from(hi & 63) } else { 63 };
        let width = end - start + 1;
        let bits = if width == 64 {
            u64::MAX
        } else {
            ((1u64 << width) - 1) << start
        };
        *word |= bits;
    }
}

#[inline]
fn mask_allows_byte(mask: &[u64; 4], b: u8) -> bool {
    (mask[(b >> 6) as usize] >> (b & 63)) & 1 != 0
}

#[inline]
fn utf8_lead_byte(cp: u32) -> u8 {
    if cp <= 0x7F {
        cp as u8
    } else if cp <= 0x07FF {
        0xC0 | ((cp >> 6) as u8)
    } else if cp <= 0xFFFF {
        0xE0 | ((cp >> 12) as u8)
    } else {
        0xF0 | ((cp >> 18) as u8)
    }
}

impl CharClass {
    /// Set bits in `mask` for every UTF-8 leading byte that can begin a valid
    /// scalar value matched by this class.
    fn set_first_bytes(&self, mask: &mut [u64; 4]) {
        if !self.negated {
            for &(lo_c, hi_c) in &self.ranges {
                let lo = u32::from(lo_c);
                let hi = u32::from(hi_c);
                if lo <= 0x7F {
                    set_byte_range(mask, lo as u8, hi.min(0x7F) as u8);
                }
                if hi >= 0x80 {
                    let a = lo.max(0x80);
                    set_byte_range(mask, utf8_lead_byte(a), utf8_lead_byte(hi));
                }
            }
            return;
        }

        // Negated: ASCII bytes 0x00..=0x7F are exact complements of positive ranges.
        let mut pos_ascii = [0u64; 4];
        for &(lo_c, hi_c) in &self.ranges {
            let lo = u32::from(lo_c);
            if lo > 0x7F {
                break;
            }
            let hi = u32::from(hi_c).min(0x7F);
            set_byte_range(&mut pos_ascii, lo as u8, hi as u8);
        }
        mask[0] |= !pos_ascii[0];
        mask[1] |= !pos_ascii[1];

        // Non-ASCII valid UTF-8 lead bytes (0xC2..=0xF4): allow b0 iff its
        // valid scalar range is not completely covered by a merged excluded range.
        let mut r_idx = 0usize;
        for b0 in 0xC2u8..=0xF4 {
            let Some((lo, hi)) = utf8_prefix_range(&[b0]) else {
                continue;
            };
            while r_idx < self.ranges.len() && u32::from(self.ranges[r_idx].1) < lo {
                r_idx += 1;
            }
            let covered = self
                .ranges
                .get(r_idx)
                .is_some_and(|&(r_lo, r_hi)| u32::from(r_lo) <= lo && u32::from(r_hi) >= hi);
            if !covered {
                set_byte(mask, b0);
            }
        }
    }
}

const MAX_FREE_STACKS: usize = 1024;

#[inline]
fn clone_stack(free: &mut Vec<Vec<u32>>, src: &[u32]) -> Vec<u32> {
    let mut v = free.pop().unwrap_or_default();
    v.clear();
    v.extend_from_slice(src);
    v
}

#[inline]
fn recycle_stack(free: &mut Vec<Vec<u32>>, mut v: Vec<u32>) {
    if free.len() < MAX_FREE_STACKS {
        v.clear();
        free.push(v);
    }
}

#[derive(Default)]
struct EpsilonScratch {
    work: Vec<Vec<u32>>,
    consuming: Vec<Vec<u32>>,
    seen_eps: HashSet<Vec<u32>>,
    seen_cons: HashSet<Vec<u32>>,
    free_stacks: Vec<Vec<u32>>,
}

impl EpsilonScratch {
    fn reset_for_expand(&mut self) {
        for v in self.seen_eps.drain() {
            recycle_stack(&mut self.free_stacks, v);
        }
        for v in self.seen_cons.drain() {
            recycle_stack(&mut self.free_stacks, v);
        }
        for v in self.consuming.drain(..) {
            recycle_stack(&mut self.free_stacks, v);
        }
    }
}

#[derive(Default)]
struct MatchScratch {
    probe_stacks: Vec<Vec<u32>>,
    probe_accept: bool,
    probe_partial: [u8; 3],
    probe_partial_len: u8,
    eps: EpsilonScratch,
}

impl MatchScratch {
    fn reset_from(&mut self, src: &GrammarState) {
        while self.probe_stacks.len() > src.stacks.len() {
            if let Some(v) = self.probe_stacks.pop() {
                recycle_stack(&mut self.eps.free_stacks, v);
            }
        }
        for (i, s) in src.stacks.iter().enumerate() {
            if i < self.probe_stacks.len() {
                self.probe_stacks[i].clear();
                self.probe_stacks[i].extend_from_slice(s);
            } else {
                self.probe_stacks
                    .push(clone_stack(&mut self.eps.free_stacks, s));
            }
        }
        self.probe_accept = src.accept;
        self.probe_partial = src.partial;
        self.probe_partial_len = src.partial_len;
    }

    fn feed_char(&mut self, grammar: &CompiledGrammar, ch: char) -> bool {
        self.eps.work.clear();
        for stack in &self.probe_stacks {
            let Some(&pc) = stack.last() else {
                continue;
            };
            if op_matches_char(&grammar.ops[pc as usize], ch) {
                let mut advanced = clone_stack(&mut self.eps.free_stacks, stack);
                if let Some(top) = advanced.last_mut() {
                    *top = pc + 1;
                }
                self.eps.work.push(advanced);
            }
        }
        if self.eps.work.is_empty() {
            return false;
        }
        self.probe_accept = expand_epsilon_with(grammar, &mut self.eps);
        std::mem::swap(&mut self.probe_stacks, &mut self.eps.consuming);
        true
    }

    fn feed_byte(&mut self, grammar: &CompiledGrammar, b: u8) -> bool {
        if self.probe_partial_len == 0 {
            let Some(expected) = utf8_seq_len(b) else {
                return false;
            };
            if expected == 1 {
                return self.feed_char(grammar, char::from(b));
            }
            let Some((lo, hi)) = utf8_prefix_range(&[b]) else {
                return false;
            };
            if !stacks_can_match_range(grammar, &self.probe_stacks, lo, hi) {
                return false;
            }
            self.probe_partial[0] = b;
            self.probe_partial_len = 1;
            true
        } else {
            let b0 = self.probe_partial[0];
            let Some(expected) = utf8_seq_len(b0) else {
                return false;
            };
            let len = self.probe_partial_len as usize;
            let mut tmp = [0u8; 4];
            tmp[..len].copy_from_slice(&self.probe_partial[..len]);
            tmp[len] = b;
            let new_len = len + 1;
            if new_len == expected as usize {
                let Ok(s) = std::str::from_utf8(&tmp[..new_len]) else {
                    return false;
                };
                let Some(ch) = s.chars().next() else {
                    return false;
                };
                if !self.feed_char(grammar, ch) {
                    return false;
                }
                self.probe_partial_len = 0;
                true
            } else {
                let Some((lo, hi)) = utf8_prefix_range(&tmp[..new_len]) else {
                    return false;
                };
                if !stacks_can_match_range(grammar, &self.probe_stacks, lo, hi) {
                    return false;
                }
                self.probe_partial[len] = b;
                self.probe_partial_len = new_len as u8;
                true
            }
        }
    }
}

/// Expand all epsilon transitions currently queued in `eps.work`, storing
/// consuming stacks in `eps.consuming` and returning whether `ACCEPT`
/// (empty stack) is reachable.
fn expand_epsilon_with(grammar: &CompiledGrammar, eps: &mut EpsilonScratch) -> bool {
    eps.reset_for_expand();
    let mut accept = false;

    while let Some(mut stack) = eps.work.pop() {
        let Some(&pc_u32) = stack.last() else {
            accept = true;
            recycle_stack(&mut eps.free_stacks, stack);
            continue;
        };
        let pc = pc_u32 as usize;
        match &grammar.ops[pc] {
            Op::Char(_) | Op::Class(_) => {
                if eps.consuming.len() < MAX_STATES && !eps.seen_cons.contains(&stack) {
                    eps.seen_cons
                        .insert(clone_stack(&mut eps.free_stacks, &stack));
                    eps.consuming.push(stack);
                } else {
                    recycle_stack(&mut eps.free_stacks, stack);
                }
            }
            Op::Return => {
                stack.pop();
                if eps.seen_eps.len() < MAX_STATES * 4 && !eps.seen_eps.contains(&stack) {
                    eps.seen_eps
                        .insert(clone_stack(&mut eps.free_stacks, &stack));
                    eps.work.push(stack);
                } else {
                    recycle_stack(&mut eps.free_stacks, stack);
                }
            }
            Op::Jump(target) => {
                if let Some(top) = stack.last_mut() {
                    *top = *target as u32;
                }
                if eps.seen_eps.len() < MAX_STATES * 4 && !eps.seen_eps.contains(&stack) {
                    eps.seen_eps
                        .insert(clone_stack(&mut eps.free_stacks, &stack));
                    eps.work.push(stack);
                } else {
                    recycle_stack(&mut eps.free_stacks, stack);
                }
            }
            Op::Split(a, b) => {
                if eps.seen_eps.len() < MAX_STATES * 4 {
                    let mut branch_b = clone_stack(&mut eps.free_stacks, &stack);
                    if let Some(top) = branch_b.last_mut() {
                        *top = *b as u32;
                    }
                    if !eps.seen_eps.contains(&branch_b) {
                        eps.seen_eps
                            .insert(clone_stack(&mut eps.free_stacks, &branch_b));
                        eps.work.push(branch_b);
                    } else {
                        recycle_stack(&mut eps.free_stacks, branch_b);
                    }
                    if let Some(top) = stack.last_mut() {
                        *top = *a as u32;
                    }
                    if !eps.seen_eps.contains(&stack) {
                        eps.seen_eps
                            .insert(clone_stack(&mut eps.free_stacks, &stack));
                        eps.work.push(stack);
                    } else {
                        recycle_stack(&mut eps.free_stacks, stack);
                    }
                } else {
                    recycle_stack(&mut eps.free_stacks, stack);
                }
            }
            Op::Call(rule_id) => {
                let next_pc = pc + 1;
                let entry = grammar.rule_entry[*rule_id] as u32;
                if is_tail_return(&grammar.ops, next_pc) {
                    // Tail-call optimization keeps stack depth O(1) on right recursion.
                    if let Some(top) = stack.last_mut() {
                        *top = entry;
                    }
                } else {
                    if stack.len() >= MAX_STACK_DEPTH {
                        recycle_stack(&mut eps.free_stacks, stack);
                        continue;
                    }
                    if let Some(top) = stack.last_mut() {
                        *top = next_pc as u32;
                    }
                    stack.push(entry);
                }
                if eps.seen_eps.len() < MAX_STATES * 4 && !eps.seen_eps.contains(&stack) {
                    eps.seen_eps
                        .insert(clone_stack(&mut eps.free_stacks, &stack));
                    eps.work.push(stack);
                } else {
                    recycle_stack(&mut eps.free_stacks, stack);
                }
            }
        }
    }

    accept
}

/// Expected UTF-8 sequence length from a valid leading byte, or `None` if invalid.
#[inline]
fn utf8_seq_len(b0: u8) -> Option<u8> {
    match b0 {
        0x00..=0x7F => Some(1),
        0xC2..=0xDF => Some(2),
        0xE0..=0xEF => Some(3),
        0xF0..=0xF4 => Some(4),
        _ => None,
    }
}

/// Check continuation byte validity for the partial UTF-8 sequence and return
/// the contiguous valid Unicode scalar range `[lo, hi]` reachable from it.
fn utf8_prefix_range(partial: &[u8]) -> Option<(u32, u32)> {
    match partial {
        [b0] => match *b0 {
            0x00..=0x7F => Some((u32::from(*b0), u32::from(*b0))),
            0xC2..=0xDF => {
                let base = u32::from(b0 & 0x1F) << 6;
                Some((base, base | 0x3F))
            }
            0xE0 => Some((0x0800, 0x0FFF)),
            0xED => Some((0xD000, 0xD7FF)),
            0xE1..=0xEC | 0xEE..=0xEF => {
                let base = u32::from(b0 & 0x0F) << 12;
                Some((base, base | 0x0FFF))
            }
            0xF0 => Some((0x1_0000, 0x3_FFFF)),
            0xF4 => Some((0x10_0000, 0x10_FFFF)),
            0xF1..=0xF3 => {
                let base = u32::from(b0 & 0x07) << 18;
                Some((base, base | 0x3_FFFF))
            }
            _ => None,
        },
        [b0, b1] => {
            let valid_b1 = match *b0 {
                0xE0 => (0xA0..=0xBF).contains(b1),
                0xED => (0x80..=0x9F).contains(b1),
                0xF0 => (0x90..=0xBF).contains(b1),
                0xF4 => (0x80..=0x8F).contains(b1),
                0xC2..=0xDF | 0xE1..=0xEC | 0xEE..=0xEF | 0xF1..=0xF3 => (0x80..=0xBF).contains(b1),
                _ => false,
            };
            if !valid_b1 {
                return None;
            }
            match *b0 {
                0xC2..=0xDF => {
                    let cp = (u32::from(b0 & 0x1F) << 6) | u32::from(b1 & 0x3F);
                    Some((cp, cp))
                }
                0xE0..=0xEF => {
                    let base = (u32::from(b0 & 0x0F) << 12) | (u32::from(b1 & 0x3F) << 6);
                    Some((base, base | 0x3F))
                }
                0xF0..=0xF4 => {
                    let base = (u32::from(b0 & 0x07) << 18) | (u32::from(b1 & 0x3F) << 12);
                    Some((base, base | 0x0FFF))
                }
                _ => None,
            }
        }
        [b0, b1, b2] => {
            if !(0x80..=0xBF).contains(b2) {
                return None;
            }
            let valid_b1 = match *b0 {
                0xE0 => (0xA0..=0xBF).contains(b1),
                0xED => (0x80..=0x9F).contains(b1),
                0xF0 => (0x90..=0xBF).contains(b1),
                0xF4 => (0x80..=0x8F).contains(b1),
                0xE1..=0xEC | 0xEE..=0xEF | 0xF1..=0xF3 => (0x80..=0xBF).contains(b1),
                _ => false,
            };
            if !valid_b1 {
                return None;
            }
            match *b0 {
                0xE0..=0xEF => {
                    let cp = (u32::from(b0 & 0x0F) << 12)
                        | (u32::from(b1 & 0x3F) << 6)
                        | u32::from(b2 & 0x3F);
                    Some((cp, cp))
                }
                0xF0..=0xF4 => {
                    let base = (u32::from(b0 & 0x07) << 18)
                        | (u32::from(b1 & 0x3F) << 12)
                        | (u32::from(b2 & 0x3F) << 6);
                    Some((base, base | 0x3F))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

#[inline]
fn op_matches_char(op: &Op, ch: char) -> bool {
    match op {
        Op::Char(c) => *c == ch,
        Op::Class(cc) => cc.matches(ch),
        _ => false,
    }
}

#[inline]
fn op_matches_range(op: &Op, lo: u32, hi: u32) -> bool {
    match op {
        Op::Char(c) => {
            let v = u32::from(*c);
            v >= lo && v <= hi
        }
        Op::Class(cc) => cc.matches_any_in_range(lo, hi),
        _ => false,
    }
}

#[inline]
fn stacks_can_match_char(grammar: &CompiledGrammar, stacks: &[Vec<u32>], ch: char) -> bool {
    stacks.iter().any(|stack| {
        stack
            .last()
            .is_some_and(|&pc| op_matches_char(&grammar.ops[pc as usize], ch))
    })
}

#[inline]
fn stacks_can_match_range(
    grammar: &CompiledGrammar,
    stacks: &[Vec<u32>],
    lo: u32,
    hi: u32,
) -> bool {
    stacks.iter().any(|stack| {
        stack
            .last()
            .is_some_and(|&pc| op_matches_range(&grammar.ops[pc as usize], lo, hi))
    })
}

impl GrammarState {
    /// Start recognizing from the grammar's `root` rule.
    pub fn new(grammar: &Grammar) -> Self {
        let entry = grammar.compiled.rule_entry[grammar.compiled.root] as u32;
        let mut eps = EpsilonScratch::default();
        eps.work.push(vec![entry]);
        let accept = expand_epsilon_with(&grammar.compiled, &mut eps);
        Self {
            grammar: Arc::clone(&grammar.compiled),
            stacks: eps.consuming,
            accept,
            partial: [0; 3],
            partial_len: 0,
        }
    }

    /// True iff `root` has a complete accepting parse at a valid UTF-8 boundary.
    pub fn is_complete(&self) -> bool {
        self.partial_len == 0 && self.accept
    }

    /// Return a 256-bit mask of first bytes that may validly follow this state.
    ///
    /// Bit `b` is `(mask[b >> 6] >> (b & 63)) & 1`.
    /// At a UTF-8 code-point boundary (`partial_len == 0`), the mask is exact
    /// against [`Self::can_accept_bytes`]`(&[b])`. When mid-codepoint
    /// (`partial_len > 0`), all UTF-8 continuation bytes `0x80..=0xBF` are
    /// conservatively marked while any active stack remains.
    pub fn allowed_first_bytes(&self) -> [u64; 4] {
        if self.stacks.is_empty() {
            return [0; 4];
        }
        if self.partial_len > 0 {
            return [0, 0, u64::MAX, 0];
        }
        let mut mask = [0u64; 4];
        let mut utf8_buf = [0u8; 4];
        for stack in &self.stacks {
            let Some(&pc) = stack.last() else {
                continue;
            };
            match &self.grammar.ops[pc as usize] {
                Op::Char(ch) => {
                    let b0 = ch.encode_utf8(&mut utf8_buf).as_bytes()[0];
                    set_byte(&mut mask, b0);
                }
                Op::Class(cc) => {
                    cc.set_first_bytes(&mut mask);
                }
                _ => {}
            }
        }
        mask
    }

    fn simulate_bytes_with(&self, bytes: &[u8], scratch: &mut MatchScratch) -> bool {
        scratch.reset_from(self);
        for &b in bytes {
            if !scratch.feed_byte(&self.grammar, b) {
                return false;
            }
        }
        true
    }

    fn can_accept_bytes_with(&self, bytes: &[u8], scratch: &mut MatchScratch) -> bool {
        if bytes.is_empty() {
            return self.accept || !self.stacks.is_empty();
        }
        // Fast zero-allocation rejection on the first byte.
        if self.partial_len == 0 {
            let b0 = bytes[0];
            let Some(expected) = utf8_seq_len(b0) else {
                return false;
            };
            if expected == 1 {
                if !stacks_can_match_char(&self.grammar, &self.stacks, char::from(b0)) {
                    return false;
                }
            } else {
                let Some((lo, hi)) = utf8_prefix_range(&[b0]) else {
                    return false;
                };
                if !stacks_can_match_range(&self.grammar, &self.stacks, lo, hi) {
                    return false;
                }
            }
            if bytes.len() == 1 {
                return true;
            }
        }
        self.simulate_bytes_with(bytes, scratch)
    }

    /// Check whether feeding `bytes` leaves at least one valid partial or complete parse.
    pub fn can_accept_bytes(&self, bytes: &[u8]) -> bool {
        let mut scratch = MatchScratch::default();
        self.can_accept_bytes_with(bytes, &mut scratch)
    }

    /// Commit `bytes`, updating internal matcher state.
    pub fn advance_bytes(&mut self, bytes: &[u8]) -> Result<(), Error> {
        if bytes.is_empty() {
            return Ok(());
        }
        let mut scratch = MatchScratch::default();
        scratch.reset_from(self);
        for &b in bytes {
            if !scratch.feed_byte(&self.grammar, b) {
                return Err(Error::Invalid("input rejected by grammar"));
            }
        }
        std::mem::swap(&mut self.stacks, &mut scratch.probe_stacks);
        self.accept = scratch.probe_accept;
        self.partial = scratch.probe_partial;
        self.partial_len = scratch.probe_partial_len;
        Ok(())
    }

    #[inline]
    fn allow_token<'a>(
        &self,
        id: usize,
        piece_of: &impl Fn(usize) -> Option<&'a [u8]>,
        is_end: &impl Fn(usize) -> bool,
    ) -> bool {
        if is_end(id) {
            return self.is_complete();
        }
        match piece_of(id) {
            Some(piece) if !piece.is_empty() => self.can_accept_bytes(piece),
            _ => false,
        }
    }

    /// Pick the highest-scoring token allowed by the grammar.
    ///
    /// Fast path: checks the top-1 raw token first without sorting. When top-1
    /// is rejected, computes a 256-bit [`Self::allowed_first_bytes`] mask once,
    /// filters out invalid first bytes before sorting, and reuses a single
    /// scratch buffer across remaining multi-byte candidate checks.
    pub fn pick_greedy<'a>(
        &self,
        raw_scores: &[f32],
        piece_of: impl Fn(usize) -> Option<&'a [u8]>,
        is_end: impl Fn(usize) -> bool,
    ) -> Result<usize, Error> {
        let mut best_id: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        for (id, &score) in raw_scores.iter().enumerate() {
            if score.is_nan() || score == f32::INFINITY {
                return Err(Error::InvalidLogits);
            }
            if score > best_score {
                best_id = Some(id);
                best_score = score;
            }
        }
        let top = best_id.ok_or(Error::InvalidLogits)?;
        if self.allow_token(top, &piece_of, &is_end) {
            return Ok(top);
        }

        let complete = self.is_complete();
        let mask = self.allowed_first_bytes();
        let mut candidates: Vec<(usize, f32)> = raw_scores
            .iter()
            .enumerate()
            .filter_map(|(id, &score)| {
                if id == top || score == f32::NEG_INFINITY {
                    return None;
                }
                if is_end(id) {
                    return complete.then_some((id, score));
                }
                let piece = piece_of(id)?;
                if piece.is_empty() || !mask_allows_byte(&mask, piece[0]) {
                    return None;
                }
                Some((id, score))
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let partial = self.partial_len != 0;
        let mut scratch = MatchScratch::default();
        for (id, _) in candidates {
            if is_end(id) {
                return Ok(id);
            }
            let Some(piece) = piece_of(id) else {
                continue;
            };
            if piece.is_empty() || !mask_allows_byte(&mask, piece[0]) {
                continue;
            }
            if piece.len() == 1 && !partial {
                return Ok(id);
            }
            if self.simulate_bytes_with(piece, &mut scratch) {
                return Ok(id);
            }
        }
        Err(Error::InvalidLogits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn accepts_all(src: &str, input: &str) -> bool {
        let g = Grammar::parse(src).unwrap();
        let mut s = GrammarState::new(&g);
        if s.advance_bytes(input.as_bytes()).is_err() {
            return false;
        }
        s.is_complete()
    }

    #[test]
    fn json_object_and_array_grammar() {
        let src = r#"
            # JSON grammar with comments
            root   ::= object | array
            object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
            array  ::= "[" ws ( value ("," ws value)* )? "]" ws
            value  ::= object | array | string | number | ("true" | "false" | "null") ws
            string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
            number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
            ws     ::= ([ \t\n\r])*
        "#;
        assert!(accepts_all(
            src,
            r#"{"a": 1, "b": [true, false, null, "hi\n"]}"#
        ));
        assert!(accepts_all(src, r#"[{"k": -3.14e+2}, {}, []]"#));
        assert!(accepts_all(src, r#"{"u": "\u0041"}"#));
        assert!(!accepts_all(src, r#"{"a": }"#));
        assert!(!accepts_all(src, r#"{"a": 1,}"#));
        assert!(!accepts_all(src, r#"{"a": "\u004"}"#));
        assert!(!accepts_all(src, r#"42"#));
    }

    #[test]
    fn voice_command_grammar() {
        let src = r#"root ::= ("read" | "write") " " [A-Z]{2} " " [0-9]+ " " [0-9]+"#;
        assert!(accepts_all(src, "read AB 12 345"));
        assert!(accepts_all(src, "write ZZ 0 9"));
        assert!(!accepts_all(src, "delete AB 12 345"));
        assert!(!accepts_all(src, "read A 12 345"));
        assert!(!accepts_all(src, "read ABC 12 345"));
        assert!(!accepts_all(src, "read ab 12 345"));
        assert!(!accepts_all(src, "read AB 12"));
    }

    #[test]
    fn negated_classes_and_bounded_repetition() {
        let line_src = r#"root ::= [^\n]+ "\n""#;
        assert!(accepts_all(line_src, "hello world\n"));
        assert!(accepts_all(line_src, "héllo 🚀\n"));
        assert!(!accepts_all(line_src, "\n"));
        assert!(!accepts_all(line_src, "a\nb\n"));

        let rep_src = r#"root ::= "a"{2,4} "b"{2} "c"{1,}"#;
        assert!(accepts_all(rep_src, "aabbc"));
        assert!(accepts_all(rep_src, "aaaabbccc"));
        assert!(!accepts_all(rep_src, "abbc"));
        assert!(!accepts_all(rep_src, "aaaaabbc"));
        assert!(!accepts_all(rep_src, "aabc"));
        assert!(!accepts_all(rep_src, "aabb"));
    }

    #[test]
    fn multibyte_utf8_split_across_tokens() {
        let src = r#"root ::= "ok:" "é🚀" "!""#;
        let g = Grammar::parse(src).unwrap();
        let mut s = GrammarState::new(&g);
        let full = "ok:é🚀!".as_bytes();
        // Feed strictly one byte at a time, splitting both 2-byte 'é' and 4-byte '🚀'.
        for (i, &b) in full.iter().enumerate() {
            assert!(!s.is_complete(), "should not be complete before byte {i}");
            assert!(s.can_accept_bytes(&[b]), "rejected valid byte {i} ({b:#x})");
            s.advance_bytes(&[b]).unwrap();
        }
        assert!(s.is_complete());

        // Invalid UTF-8 continuation / lead bytes rejected immediately.
        let any_src = r#"root ::= [^x]+"#;
        let any_g = Grammar::parse(any_src).unwrap();
        let s = GrammarState::new(&any_g);
        assert!(!s.can_accept_bytes(&[0xFF]));
        assert!(!s.can_accept_bytes(&[0x80]));
        assert!(!s.can_accept_bytes(&[0xC0, 0xAF])); // overlong
        assert!(!s.can_accept_bytes(&[0xED, 0xA0, 0x80])); // surrogate
        assert!(s.can_accept_bytes(&"é".as_bytes()[..1]));
        assert!(s.can_accept_bytes(&"🚀".as_bytes()[..2]));
    }

    #[test]
    fn eos_gating_and_pick_greedy() {
        let src = r#"root ::= "yes" | "no""#;
        let g = Grammar::parse(src).unwrap();
        let mut s = GrammarState::new(&g);
        // Vocab: 0=EOS, 1="maybe", 2="y", 3="es", 4="" (empty non-EOS), 5="no"
        let pieces: &[&[u8]] = &[b"", b"maybe", b"y", b"es", b"", b"no"];
        let is_end = |id: usize| id == 0;
        let piece_of = |id: usize| Some(pieces[id]);

        // EOS and empty non-EOS and "maybe" must all be skipped even with highest scores.
        let scores = [10.0f32, 9.0, 2.0, 1.0, 11.0, 1.5];
        assert_eq!(s.pick_greedy(&scores, piece_of, is_end).unwrap(), 2);
        s.advance_bytes(pieces[2]).unwrap();
        assert!(!s.is_complete());

        // Still incomplete after "y"; EOS blocked, must pick "es" (id 3).
        let scores2 = [100.0f32, 50.0, 40.0, 1.0, 60.0, 30.0];
        assert_eq!(s.pick_greedy(&scores2, piece_of, is_end).unwrap(), 3);
        s.advance_bytes(pieces[3]).unwrap();
        assert!(s.is_complete());

        // Now complete; EOS (id 0) is allowed and wins fast path.
        let scores3 = [5.0f32, 1.0, 1.0, 1.0, 1.0, 1.0];
        assert_eq!(s.pick_greedy(&scores3, piece_of, is_end).unwrap(), 0);
    }

    #[test]
    fn rejects_invalid_grammars() {
        for bad in [
            "",
            "foo ::= \"a\"",                       // missing root
            "root ::= missing",                    // undefined ref
            "root ::= \"a\"\nroot ::= \"b\"",      // duplicate rule
            "root ::= root \"a\"",                 // direct left recursion
            "root ::= b \"x\"\nb ::= root \"y\"",  // indirect left recursion
            "root ::= a? root \"x\"\na ::= \"z\"", // nullable-prefixed left recursion
            "root ::= \"unterminated",             // unterminated string
            "root ::= [z-a]",                      // reversed range
            "root ::= []",                         // empty class
            "root ::= \"a\"{5,2}",                 // min > max
            "root ::= \"a\"{9999}",                // exceeds max quantifier
            "root ::= (\"a\"",                     // unmatched '('
            "root ::= \"a\")",                     // unmatched ')'
            "root ::= \"\\q\"",                    // unknown escape
        ] {
            assert!(Grammar::parse(bad).is_err(), "expected error for: {bad}");
        }
    }

    #[test]
    fn reads_the_spellings_of_schema_converters() {
        let g = Grammar::parse(
            "root ::= userName \" \" . [\\[\\]] * 2nd ?\nuserName ::= [A-Z] +\n2nd ::= \"!\"",
        )
        .unwrap();
        for (text, fits) in [("AB x[]!", true), ("A \u{1F33F}", true), ("a x", false)] {
            let mut s = GrammarState::new(&g);
            assert_eq!(s.advance_bytes(text.as_bytes()).is_ok(), fits, "{text}");
        }
    }

    #[test]
    fn unicode_escapes_and_right_recursion() {
        let src = r#"root ::= "\x41" "\u00E9" "\U0001F680""#;
        assert!(accepts_all(src, "Aé🚀"));

        // Right-recursive rule should stay O(1) stack depth.
        let rr = r#"root ::= "a" root | "b""#;
        let g = Grammar::parse(rr).unwrap();
        let mut s = GrammarState::new(&g);
        for _ in 0..500 {
            s.advance_bytes(b"a").unwrap();
            assert!(!s.is_complete());
            assert_eq!(s.stacks.len(), 2);
            assert!(s.stacks.iter().all(|st| st.len() == 1));
        }
        s.advance_bytes(b"b").unwrap();
        assert!(s.is_complete());
    }

    fn assert_mask_sound(label: &str, state: &GrammarState) {
        let mask = state.allowed_first_bytes();
        for b in 0u8..=255 {
            let allowed_by_sim = state.can_accept_bytes(&[b]);
            let allowed_by_mask = mask_allows_byte(&mask, b);
            assert!(
                !allowed_by_sim || allowed_by_mask,
                "{label}: false negative for byte {b:#04x} (partial_len={})",
                state.partial_len
            );
            if state.partial_len == 0 {
                assert_eq!(
                    allowed_by_mask, allowed_by_sim,
                    "{label}: mask not exact at code-point boundary for byte {b:#04x}"
                );
            }
        }
    }

    fn reference_pick_greedy<'a>(
        state: &GrammarState,
        raw_scores: &[f32],
        piece_of: impl Fn(usize) -> Option<&'a [u8]>,
        is_end: impl Fn(usize) -> bool,
    ) -> Result<usize, Error> {
        let mut best_id: Option<usize> = None;
        let mut best_score = f32::NEG_INFINITY;
        for (id, &score) in raw_scores.iter().enumerate() {
            if score.is_nan() || score == f32::INFINITY {
                return Err(Error::InvalidLogits);
            }
            if score > best_score {
                best_id = Some(id);
                best_score = score;
            }
        }
        let top = best_id.ok_or(Error::InvalidLogits)?;
        if state.allow_token(top, &piece_of, &is_end) {
            return Ok(top);
        }
        let mut candidates: Vec<(usize, f32)> = raw_scores
            .iter()
            .enumerate()
            .filter_map(|(id, &score)| {
                (id != top && score != f32::NEG_INFINITY).then_some((id, score))
            })
            .collect();
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for (id, _) in candidates {
            if state.allow_token(id, &piece_of, &is_end) {
                return Ok(id);
            }
        }
        Err(Error::InvalidLogits)
    }

    #[test]
    fn allowed_first_bytes_soundness_across_grammars() {
        // 1. Voice command grammar at every step through completion.
        let vc =
            Grammar::parse(r#"root ::= ("read" | "write") " " [A-Z]{2} " " [0-9]+ " " [0-9]+"#)
                .unwrap();
        let mut s = GrammarState::new(&vc);
        assert_mask_sound("vc/init", &s);
        for (i, &b) in b"read AB 12 34".iter().enumerate() {
            s.advance_bytes(&[b]).unwrap();
            assert_mask_sound(&format!("vc/step-{i}"), &s);
        }
        assert!(s.is_complete());

        // 2. JSON grammar across object, string, escape, number, and complete states.
        let json = Grammar::parse(
            r#"
            root   ::= object | array
            object ::= "{" ws ( string ":" ws value ("," ws string ":" ws value)* )? "}" ws
            array  ::= "[" ws ( value ("," ws value)* )? "]" ws
            value  ::= object | array | string | number | ("true" | "false" | "null") ws
            string ::= "\"" ( [^"\\\x00-\x1f] | "\\" (["\\/bfnrt] | "u" [0-9a-fA-F]{4}) )* "\"" ws
            number ::= ("-"? ([0-9] | [1-9] [0-9]*)) ("." [0-9]+)? ([eE] [-+]? [0-9]+)? ws
            ws     ::= ([ \t\n\r])*
        "#,
        )
        .unwrap();
        let mut js = GrammarState::new(&json);
        assert_mask_sound("json/init", &js);
        for (i, chunk) in [
            b"{" as &[u8],
            b"\"k\": ",
            b"\"hi\\",
            b"u004",
            b"1",
            b"\"",
            b", \"n\": -",
            b"12",
            b".5",
            b"}",
        ]
        .iter()
        .enumerate()
        {
            js.advance_bytes(chunk).unwrap();
            assert_mask_sound(&format!("json/chunk-{i}"), &js);
        }
        assert!(js.is_complete());

        // 3. Negated character classes including boundary/surrogate-adjacent ranges.
        for (label, src) in [
            ("neg/newline", r#"root ::= [^\n]+ "\n""#),
            ("neg/json-str", r#"root ::= [^"\\\x00-\x1f]+"#),
            ("neg/2byte-all", r#"root ::= [^\u0080-\u07FF]+"#),
            ("neg/ed-partial", r#"root ::= [^\uD000-\uD7FE]+"#),
            ("neg/ed-full", r#"root ::= [^\uD000-\uD7FF]+"#),
            ("neg/surr-span", r#"root ::= [^\uD7FF-\uE000]+"#),
            ("neg/f0-partial", r#"root ::= [^\U00010000-\U0003FFFE]+"#),
            ("neg/f4-full", r#"root ::= [^\U00100000-\U0010FFFF]+"#),
            ("neg/all", r#"root ::= [^\x00-\U0010FFFF]"#),
            (
                "pos/utf8-span",
                r#"root ::= [\u0070-\uD7FF\uE000-\U00100000]"#,
            ),
        ] {
            let g = Grammar::parse(src).unwrap();
            let st = GrammarState::new(&g);
            assert_mask_sound(label, &st);
        }

        // 4. Multi-byte UTF-8 mid-codepoint states (2-, 3-, and 4-byte code points).
        let utf8_g = Grammar::parse(r#"root ::= "é中🚀""#).unwrap();
        let mut us = GrammarState::new(&utf8_g);
        let full = "é中🚀".as_bytes();
        for (i, &b) in full.iter().enumerate() {
            assert_mask_sound(&format!("utf8/before-{i}"), &us);
            us.advance_bytes(&[b]).unwrap();
        }
        assert_mask_sound("utf8/complete", &us);
        assert_eq!(us.allowed_first_bytes(), [0; 4]);

        // Mid-codepoint on negated class for boundary lead bytes 0xE0, 0xED, 0xF0, 0xF4.
        let any_g = Grammar::parse(r#"root ::= [^x]+"#).unwrap();
        for lead in [0xE0u8, 0xED, 0xF0, 0xF4] {
            let mut st = GrammarState::new(&any_g);
            st.advance_bytes(&[lead]).unwrap();
            assert_eq!(st.partial_len, 1);
            let mask = st.allowed_first_bytes();
            assert_eq!(mask, [0, 0, u64::MAX, 0]);
            assert_mask_sound(&format!("mid/{lead:#x}"), &st);
        }

        // 5. Complete state with no remaining transitions vs optional tail.
        let done_g = Grammar::parse(r#"root ::= "x""#).unwrap();
        let mut ds = GrammarState::new(&done_g);
        ds.advance_bytes(b"x").unwrap();
        assert!(ds.is_complete());
        assert_eq!(ds.allowed_first_bytes(), [0; 4]);
        assert_mask_sound("done/exact", &ds);

        let opt_g = Grammar::parse(r#"root ::= "a" "b"*"#).unwrap();
        let mut os = GrammarState::new(&opt_g);
        os.advance_bytes(b"a").unwrap();
        assert!(os.is_complete());
        assert_mask_sound("done/optional-tail", &os);
        assert!(mask_allows_byte(&os.allowed_first_bytes(), b'b'));
    }

    #[test]
    fn pick_greedy_matches_reference_for_multibyte_json_and_voice() {
        // Multi-byte UTF-8 with split code points, invalid bytes, empty piece, and ties.
        let utf8_g = Grammar::parse(r#"root ::= "café🚀""#).unwrap();
        let mut us = GrammarState::new(&utf8_g);
        let rocket = "🚀".as_bytes();
        let pieces: Vec<&[u8]> = vec![
            b"",          // 0: EOS
            b"",          // 1: empty non-EOS
            b"bad",       // 2: invalid prefix
            b"caf",       // 3: valid ASCII prefix
            b"caX",       // 4: matching byte 0, invalid byte 2
            &[0xFF],      // 5: invalid UTF-8 lead
            &[0xC3],      // 6: lead byte of 'é'
            &[0xA9],      // 7: cont byte of 'é'
            &[0x80],      // 8: wrong cont byte
            &rocket[..2], // 9: first 2 bytes of '🚀'
            &rocket[2..], // 10: last 2 bytes of '🚀'
            b"!",         // 11: trailing junk
        ];
        let is_end = |id: usize| id == 0;
        let piece_of = |id: usize| Some(pieces[id]);

        let score_sets: &[&[f32]] = &[
            &[
                99.0, 98.0, 50.0, 5.0, 40.0, 60.0, 1.0, 2.0, 3.0, 4.0, 0.0, 10.0,
            ],
            &[
                99.0, 98.0, 50.0, 1.0, 40.0, 60.0, 5.0, 5.0, 5.0, 4.0, 0.0, 10.0,
            ],
            &[
                99.0, 98.0, 50.0, 1.0, 40.0, 60.0, 2.0, 5.0, 5.0, 4.0, 0.0, 10.0,
            ],
            &[
                99.0, 98.0, 50.0, 1.0, 40.0, 60.0, 2.0, 3.0, 5.0, 8.0, 1.0, 10.0,
            ],
            &[
                99.0, 98.0, 50.0, 1.0, 40.0, 60.0, 2.0, 3.0, 5.0, 4.0, 8.0, 10.0,
            ],
            &[
                10.0, 98.0, 50.0, 1.0, 40.0, 60.0, 2.0, 3.0, 5.0, 4.0, 8.0, 10.0,
            ],
        ];
        for (step, scores) in score_sets.iter().enumerate() {
            let expected = reference_pick_greedy(&us, scores, piece_of, is_end).unwrap();
            let actual = us.pick_greedy(scores, piece_of, is_end).unwrap();
            assert_eq!(actual, expected, "utf8 step {step}");
            if !is_end(actual) {
                us.advance_bytes(pieces[actual]).unwrap();
            }
        }
        assert!(us.is_complete());

        // Voice command grammar with distractors sharing first bytes.
        let vc =
            Grammar::parse(r#"root ::= ("read" | "write") " " [A-Z]{2} " " [0-9]+ " " [0-9]+"#)
                .unwrap();
        let mut vs = GrammarState::new(&vc);
        let vc_pieces: &[&[u8]] = &[
            b"",       // 0: EOS
            b"reax",   // 1: shares "rea", fails at 'x'
            b"read ",  // 2: valid
            b"write ", // 3: valid
            b"AB",     // 4: valid
            b"Ab",     // 5: shares 'A', fails at 'b'
            b" 12",    // 6: valid
            b" 1x",    // 7: shares " 1", fails at 'x'
            b" 345",   // 8: valid
            b"",       // 9: empty non-EOS
        ];
        let vc_end = |id: usize| id == 0;
        let vc_piece = |id: usize| Some(vc_pieces[id]);
        for scores in [
            [50.0f32, 40.0, 10.0, 10.0, 1.0, 1.0, 1.0, 1.0, 1.0, 99.0],
            [50.0, 40.0, 1.0, 1.0, 10.0, 20.0, 1.0, 1.0, 1.0, 99.0],
            [50.0, 40.0, 1.0, 1.0, 1.0, 20.0, 10.0, 30.0, 1.0, 99.0],
            [50.0, 40.0, 1.0, 1.0, 1.0, 20.0, 1.0, 30.0, 10.0, 99.0],
            [5.0, 40.0, 1.0, 1.0, 1.0, 20.0, 1.0, 30.0, 1.0, 99.0],
        ] {
            let expected = reference_pick_greedy(&vs, &scores, vc_piece, vc_end).unwrap();
            let actual = vs.pick_greedy(&scores, vc_piece, vc_end).unwrap();
            assert_eq!(actual, expected);
            if !vc_end(actual) {
                vs.advance_bytes(vc_pieces[actual]).unwrap();
            }
        }
        assert!(vs.is_complete());

        // JSON grammar with distractors, multi-byte string, and EOS gating.
        let json = Grammar::parse(
            r#"
            root   ::= object
            object ::= "{" string ":" value "}"
            value  ::= "true" | "false" | "null"
            string ::= "\"" [^"\\\x00-\x1f]* "\""
        "#,
        )
        .unwrap();
        let mut js = GrammarState::new(&json);
        let j_pieces: &[&[u8]] = &[
            b"",          // 0: EOS
            b"[",         // 1: invalid root
            b"{",         // 2: valid
            b"\"caf\xC3", // 3: valid partial UTF-8 inside string
            b"\xA9\":",   // 4: finishes 'é' and closes key + ':'
            b"truX",      // 5: shares "tru", fails at 'X'
            b"true",      // 6: valid
            b"}",         // 7: valid
            b"",          // 8: empty non-EOS
        ];
        let j_end = |id: usize| id == 0;
        let j_piece = |id: usize| Some(j_pieces[id]);
        for scores in [
            [90.0f32, 80.0, 5.0, 1.0, 1.0, 1.0, 1.0, 1.0, 99.0],
            [90.0, 80.0, 1.0, 5.0, 1.0, 1.0, 1.0, 1.0, 99.0],
            [90.0, 80.0, 1.0, 1.0, 5.0, 1.0, 1.0, 1.0, 99.0],
            [90.0, 80.0, 1.0, 1.0, 1.0, 50.0, 5.0, 1.0, 99.0],
            [90.0, 80.0, 1.0, 1.0, 1.0, 50.0, 1.0, 5.0, 99.0],
            [1.0, 80.0, 1.0, 1.0, 1.0, 50.0, 1.0, 1.0, 99.0],
        ] {
            let expected = reference_pick_greedy(&js, &scores, j_piece, j_end).unwrap();
            let actual = js.pick_greedy(&scores, j_piece, j_end).unwrap();
            assert_eq!(actual, expected);
            if !j_end(actual) {
                js.advance_bytes(j_pieces[actual]).unwrap();
            }
        }
        assert!(js.is_complete());

        // Error cases: NaN, +Inf, and no allowed candidate.
        let one = Grammar::parse(r#"root ::= "a""#).unwrap();
        let os = GrammarState::new(&one);
        assert!(matches!(
            os.pick_greedy(&[f32::NAN, 1.0], |_| Some(b"a"), |_| false),
            Err(Error::InvalidLogits)
        ));
        assert!(matches!(
            os.pick_greedy(&[f32::INFINITY, 1.0], |_| Some(b"a"), |_| false),
            Err(Error::InvalidLogits)
        ));
        assert!(matches!(
            os.pick_greedy(&[1.0, 2.0], |_| Some(b"b"), |_| false),
            Err(Error::InvalidLogits)
        ));
    }
}
