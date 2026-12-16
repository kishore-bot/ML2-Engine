use ml2_compute::{
    kernel::{Kernel, Program, Target},
    simulator::{Arguments, Buffer, CpuSimulator, Error, Launch},
};
use std::sync::atomic::Ordering;

const SHAPE: Launch = Launch {
    length: 3,
    group_size: 2,
};

fn program() -> Program {
    Kernel::vector_add().compile(Target::CpuSimulator).unwrap()
}

fn args(input: &Buffer<i32>, output: &Buffer<i32>) -> Arguments {
    Arguments {
        left: input.clone(),
        right: input.clone(),
        output: output.clone(),
    }
}

#[test]
fn two_streams_retain_temporaries_and_release_scratch() {
    let mut cpu = CpuSimulator::new(60);
    let mut first = cpu.stream();
    let mut second = cpu.stream();
    let a = cpu.allocate(3).unwrap();
    a.write(&[i32::MAX, 1, -2]).unwrap();
    let b = cpu.allocate(3).unwrap();
    let c = cpu.allocate(3).unwrap();
    let p = program();
    let e = cpu
        .submit(&mut first, &p, SHAPE, args(&a, &b), &[])
        .unwrap();
    let f = cpu
        .submit(
            &mut second,
            &p,
            SHAPE,
            args(&b, &c),
            std::slice::from_ref(&e),
        )
        .unwrap();
    assert_eq!(cpu.allocated_bytes(), 60);
    assert_eq!(e.poll(), None);
    assert_eq!(b.write(&[1; 3]), Err(Error::Busy));
    assert_eq!(c.read(&mut [0; 3]), Err(Error::Busy));
    drop((a, b, p, first, second));
    cpu.wait(&f).unwrap();
    assert_eq!(e.poll(), Some(Ok(())));
    assert_eq!(cpu.allocated_bytes(), 12);
    let mut values = [0; 3];
    c.read(&mut values).unwrap();
    assert_eq!(values, [-4, 4, -8]);
    drop(c);
    assert_eq!(cpu.allocated_bytes(), 0);
}

#[test]
fn cancelled_producer_does_not_publish_or_feed_queued_consumers() {
    let mut cpu = CpuSimulator::new(1024);
    let mut stream = cpu.stream();
    let a = cpu.allocate(3).unwrap();
    let b = cpu.allocate(3).unwrap();
    b.write(&[77; 3]).unwrap();
    let e = cpu
        .submit(&mut stream, &program(), SHAPE, args(&a, &b), &[])
        .unwrap();
    let next = cpu
        .submit(&mut stream, &program(), SHAPE, args(&b, &a), &[])
        .unwrap();
    let cross = cpu
        .submit(
            &mut cpu.stream(),
            &program(),
            SHAPE,
            args(&b, &a),
            std::slice::from_ref(&e),
        )
        .unwrap();
    e.cancellation().store(true, Ordering::Relaxed);
    assert_eq!(cpu.wait(&cross), Err(Error::DependencyFailed));
    assert_eq!(cpu.wait(&next), Err(Error::DependencyFailed));
    assert_eq!(cpu.wait(&e), Err(Error::Cancelled));
    let mut values = [0; 3];
    b.read(&mut values).unwrap();
    assert_eq!(values, [77; 3]);
    let retry = cpu
        .submit(&mut stream, &program(), SHAPE, args(&b, &a), &[])
        .unwrap();
    cpu.wait(&retry).unwrap();
    a.read(&mut values).unwrap();
    assert_eq!(values, [154; 3]);
}

#[test]
fn invalid_arguments_never_pin_buffers() {
    let mut cpu = CpuSimulator::new(24);
    let other = CpuSimulator::new(24);
    let a = cpu.allocate(3).unwrap();
    let b = cpu.allocate(3).unwrap();
    let mut stream = cpu.stream();
    let p = program();
    assert!(matches!(a.view(usize::MAX, 2), Err(Error::Bounds)));
    assert!(matches!(
        cpu.allocate::<i32>(usize::MAX),
        Err(Error::Budget)
    ));
    assert_eq!(b.write(&[1; 2]), Err(Error::Bounds));
    assert_eq!(
        cpu.submit(&mut stream, &p, SHAPE, args(&a, &a), &[]).err(),
        Some(Error::AliasedOutput)
    );
    assert_eq!(
        cpu.submit(&mut other.stream(), &p, SHAPE, args(&a, &b), &[])
            .err(),
        Some(Error::ForeignResource)
    );
    let foreign = other.allocate(3).unwrap();
    assert_eq!(
        cpu.submit(&mut stream, &p, SHAPE, args(&foreign, &b), &[])
            .err(),
        Some(Error::ForeignResource)
    );
    assert_eq!(
        cpu.submit(
            &mut stream,
            &p,
            SHAPE,
            args(&a, &b.view(1, 2).unwrap()),
            &[]
        )
        .err(),
        Some(Error::Bounds)
    );
    assert_eq!(
        cpu.submit(&mut stream, &p, SHAPE, args(&a, &b), &[]).err(),
        Some(Error::Budget)
    );
    for (length, group_size) in [(0, 8), (1, 0), (u32::MAX, 64), (3, 257)] {
        let shape = Launch { length, group_size };
        assert_eq!(
            cpu.submit(&mut stream, &p, shape, args(&a, &b), &[]).err(),
            Some(Error::BadShape)
        );
    }
    b.write(&[1; 3]).unwrap();
    assert_eq!(cpu.allocated_bytes(), 24);
}

#[test]
fn bounded_queue_and_owner_drop_cancel_outstanding_events() {
    let mut cpu = CpuSimulator::new(4096);
    let mut stream = cpu.stream();
    let a = cpu.allocate(3).unwrap();
    let b = cpu.allocate(3).unwrap();
    let mut events = Vec::new();
    for _ in 0..64 {
        events.push(
            cpu.submit(&mut stream, &program(), SHAPE, args(&a, &b), &[])
                .unwrap(),
        );
    }
    assert_eq!(
        cpu.submit(&mut stream, &program(), SHAPE, args(&a, &b), &[])
            .err(),
        Some(Error::QueueFull)
    );
    let mut other = CpuSimulator::new(200);
    assert_eq!(other.wait(&events[0]), Err(Error::ForeignResource));
    assert_eq!(cpu.allocated_bytes(), 24 + 64 * 12);
    // Waiting for one event must free just one slot and leave the other
    // outstanding references pinned. A repeated wait cannot drive more work.
    let first = events.remove(0);
    cpu.wait(&first).unwrap();
    cpu.wait(&first).unwrap();
    assert_eq!(cpu.allocated_bytes(), 24 + 63 * 12);
    assert_eq!(events[0].poll(), None);
    assert_eq!(a.write(&[2; 3]), Err(Error::Busy));
    events.push(
        cpu.submit(&mut stream, &program(), SHAPE, args(&a, &b), &[])
            .unwrap(),
    );
    drop(cpu);
    assert_eq!(first.poll(), Some(Ok(())));
    assert!(
        events
            .iter()
            .all(|e| e.poll() == Some(Err(Error::Cancelled)))
    );
    b.write(&[1; 3]).unwrap();
}

#[test]
fn dependency_validation_is_atomic_and_completed_failures_propagate() {
    let mut cpu = CpuSimulator::new(60);
    let mut stream = cpu.stream();
    let a = cpu.allocate(3).unwrap();
    let b = cpu.allocate(3).unwrap();
    a.write(&[4; 3]).unwrap();
    b.write(&[7; 3]).unwrap();
    let p = program();
    let producer = cpu
        .submit(&mut stream, &p, SHAPE, args(&a, &b), &[])
        .unwrap();
    producer.cancellation().store(true, Ordering::Relaxed);
    assert_eq!(cpu.wait(&producer), Err(Error::Cancelled));
    let deps = vec![producer; 65];
    assert_eq!(
        cpu.submit(&mut stream, &p, SHAPE, args(&a, &b), &deps)
            .err(),
        Some(Error::QueueFull)
    );
    assert_eq!(cpu.allocated_bytes(), 24);
    a.write(&[5; 3]).unwrap();
    // A foreign event is invalid even if it already has a result.
    let mut local = CpuSimulator::new(36);
    let x = local.allocate(3).unwrap();
    let y = local.allocate(3).unwrap();
    assert_eq!(
        local
            .submit(&mut local.stream(), &p, SHAPE, args(&x, &y), &deps[..1])
            .err(),
        Some(Error::ForeignResource)
    );
    assert_eq!(local.allocated_bytes(), 24);
    let blocked = cpu
        .submit(&mut stream, &p, SHAPE, args(&a, &b), &deps[..64])
        .unwrap();
    let dependent = cpu
        .submit(&mut stream, &p, SHAPE, args(&b, &a), &[])
        .unwrap();
    let independent = cpu
        .submit(&mut cpu.stream(), &p, SHAPE, args(&b, &a), &[])
        .unwrap();
    drop((stream, deps));
    cpu.wait(&independent).unwrap();
    assert_eq!(blocked.poll(), Some(Err(Error::DependencyFailed)));
    assert_eq!(dependent.poll(), Some(Err(Error::DependencyFailed)));
    let mut values = [0; 3];
    a.read(&mut values).unwrap();
    assert_eq!(values, [14; 3]);
    assert_eq!(cpu.allocated_bytes(), 24);
}

#[test]
fn nested_views_preserve_guards_and_pending_work_outlives_handles() {
    let mut cpu = CpuSimulator::new(68);
    let input = cpu.allocate(5).unwrap();
    let output = cpu.allocate(6).unwrap();
    input.write(&[1, 2, 3, 4, 5]).unwrap();
    output.write(&[77; 6]).unwrap();
    let source = input.view(1, 4).unwrap().view(1, 3).unwrap();
    let target = output.view(1, 5).unwrap().view(1, 4).unwrap();
    let mut stream = cpu.stream();
    let p = program();
    let e = cpu
        .submit(&mut stream, &p, SHAPE, args(&source, &target), &[])
        .unwrap();
    let finish = cpu
        .submit(&mut stream, &p, SHAPE, args(&target, &source), &[])
        .unwrap();
    drop((stream, p, e, source, target));
    assert_eq!(output.read(&mut [0; 6]), Err(Error::Busy));
    cpu.wait(&finish).unwrap();
    finish.cancellation().store(true, Ordering::Relaxed);
    assert_eq!(cpu.wait(&finish), Ok(()));
    let mut values = [0; 6];
    output.read(&mut values).unwrap();
    assert_eq!(values, [77, 77, 6, 8, 10, 77]);
    input.read(&mut values[..5]).unwrap();
    assert_eq!(values[..5], [1, 2, 12, 16, 20]);
    assert_eq!(cpu.allocated_bytes(), 44);
}

#[test]
fn default_initializer_cannot_double_spend_the_payload_budget() {
    thread_local! {
        static CPU: CpuSimulator = CpuSimulator::new(4);
    }
    #[derive(Clone, Copy)]
    struct Element([u8; 4]);

    impl Default for Element {
        fn default() -> Self {
            CPU.with(|cpu| {
                assert!(matches!(cpu.allocate::<u8>(1), Err(Error::Budget)));
            });
            Self([1; 4])
        }
    }

    CPU.with(|cpu| {
        let a = cpu.allocate::<Element>(1).unwrap();
        let mut out = [Element([0; 4])];
        a.read(&mut out).unwrap();
        assert_eq!(out[0].0, [1; 4]);
        drop(a);
        assert_eq!(cpu.allocated_bytes(), 0);
    });
}
