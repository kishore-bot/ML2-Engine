//! Published file SHA-256 digests from the bartowski/SmolLM2-{size}-Instruct-GGUF
//! repositories on Hugging Face. These are full GGUF hashes, not Xet IDs.
//! All entries share the same tokenizer, chat template and tied output head.
use super::Model;

const DIGESTS: [&str; 12] = [
    // SmolLM2-135M-Instruct-IQ4_XS.gguf
    "d766661c2e39c3da78d8eddf15287af263dce1eedc1c9c8093ed8e54eb067dbc",
    // SmolLM2-135M-Instruct-Q4_0.gguf
    "bcc3af2849ad6095af57e9b5cd43775256efdc66e306acb529172f92d0c04b03",
    // SmolLM2-135M-Instruct-Q4_K_M.gguf
    "2e8040ceae7815abe0dcb3540b9995eaa1fa0d2ca9e797d0a635ae4433c68c2d",
    // SmolLM2-135M-Instruct-Q8_0.gguf
    "5a1395716f7913741cc51d98581b9b1228d80987a9f7d3664106742eb06bba83",
    // SmolLM2-360M-Instruct-IQ4_XS.gguf
    "33bf63c32304b217f8bcc5b47dcb1d325b356e21282e42c758eee25c0dd83bf5",
    // SmolLM2-360M-Instruct-Q4_0.gguf
    "c3608933eb6e5763b87f769bda40c204dc158333668c7af214644fe39da58627",
    // SmolLM2-360M-Instruct-Q4_K_M.gguf
    "2fa3f013dcdd7b99f9b237717fa0b12d75bbb89984cc1274be1471a465bac9c2",
    // SmolLM2-360M-Instruct-Q8_0.gguf
    "c004ac34cce45e03e4452bca472535bc371fcb0d07ae560bba2c57ce4a284b7b",
    // SmolLM2-1.7B-Instruct-IQ4_XS.gguf
    "4d24659a8c0816cc990fe36e55428b918f341a5f36d1432a6cba10d62bd677b4",
    // SmolLM2-1.7B-Instruct-Q4_0.gguf
    "99b866e77adee858930244229afa833dbe3372a7bf122905ea506119c6911ae8",
    // SmolLM2-1.7B-Instruct-Q4_K_M.gguf
    "77665ea4815999596525c636fbeb56ba8b080b46ae85efef4f0d986a139834d7",
    // SmolLM2-1.7B-Instruct-Q8_0.gguf
    "0c6e8955788b1253f418c354a4bdc4cf507b8cfe49c48bb10c7c58ae713cfa2a",
];

impl Model {
    /// Match only the exact SmolLM2 Instruct GGUF variants supported by this build.
    pub fn is_smollm2_digest(sha256: &str) -> bool {
        DIGESTS.contains(&sha256)
    }
}

#[test]
fn pins_are_unique_and_exact() {
    for (i, hash) in DIGESTS.iter().enumerate() {
        assert_eq!(hash.len(), 64);
        assert!(hash.bytes().all(|b| b.is_ascii_hexdigit()));
        assert!(!DIGESTS[..i].contains(hash));
        assert!(Model::is_smollm2_digest(hash));
        assert!(!Model::is_smollm2_digest(&hash[..63]));
    }
}
