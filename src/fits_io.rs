//! Minimal FITS primary-HDU writer for the DDFacet image products
//! (DDFacet#25 endgame: the io= lane's FITS saving moves out of Python
//! multiprocessing into a GIL-free Rust write).
//!
//! The caller (Python) builds the header **cards** with astropy — the FITS
//! card formatting (value quoting, right-justification, HIERARCH) stays where
//! it is proven.  This module does the mechanical part: 80-byte card records,
//! the END card, 2880-byte blocking, big-endian f32 data, zero padding.
//!
//! The file layout written here is exactly what astropy's
//! `PrimaryHDU(data).writeto()` produces for a simple single-HDU,
//! BITPIX=-32, no-extension image: a header block padded with ASCII spaces,
//! an END card, then the data in big-endian byte order padded with zeros.


use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;


pub const BLOCK: usize = 2880;
pub const CARD: usize = 80;

/// The full header block: the given cards as 80-byte records, an END card,
/// space-padded to the next 2880 multiple.
pub fn header_block(cards: &[String]) -> Vec<u8> {
    let mut block: Vec<u8> = Vec::with_capacity(BLOCK * 4);
    for card in cards {
        let b = card.as_bytes();
        let n = b.len().min(CARD);
        block.extend_from_slice(&b[..n]);
        block.extend(std::iter::repeat_n(b' ', CARD - n));
    }
    // END card: "END" then spaces to column 80
    block.extend_from_slice(b"END");
    block.extend(std::iter::repeat_n(b' ', CARD - 3));
    while !block.len().is_multiple_of(BLOCK) {
        block.push(b' ');
    }
    block
}

/// The data block: the f32 slice in big-endian byte order, zero-padded to the
/// next 2880 multiple.
pub fn data_block(data: &[f32]) -> Vec<u8> {
    let mut block: Vec<u8> = Vec::with_capacity(data.len() * 4 + BLOCK);
    for v in data {
        block.extend_from_slice(&v.to_be_bytes());
    }
    while !block.len().is_multiple_of(BLOCK) {
        block.push(0);
    }
    block
}

/// Write a complete FITS primary HDU (header + data), creating/truncating
/// `path`.
pub fn write_fits(path: &Path, cards: &[String], data: &[f32]) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::new(f);
    w.write_all(&header_block(cards))?;
    w.write_all(&data_block(data))?;
    w.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    pub fn cards() -> Vec<String> {
        vec![
            "SIMPLE  =                    T".to_string(),
            "BITPIX  =                  -32".to_string(),
            "NAXIS   =                    2".to_string(),
            "NAXIS1  =                    3".to_string(),
            "NAXIS2  =                    2".to_string(),
            "CTYPE1  = 'RA---SIN'           ".to_string(),
        ]
    }

    #[test]
    fn header_block_layout() {
        let b = header_block(&cards());
        // 6 cards + END = 7 * 80 = 560 -> padded to 2880
        assert_eq!(b.len(), BLOCK);
        assert_eq!(&b[0..6], b"SIMPLE");
        assert_eq!(&b[160..163], b"NAX"); // card 2 (NAXIS) starts at 160
        // END at card 6, offset 480
        assert_eq!(&b[480..483], b"END");
        // the rest of the block is spaces
        assert!(b[563..].iter().all(|&c| c == b' '));
    }

    #[test]
    fn long_cards_are_truncated_at_80() {
        let long = vec!["X".repeat(200)];
        let b = header_block(&long);
        assert_eq!(b.len(), BLOCK);
        assert!(b[..80].iter().all(|&c| c == b'X'));
        assert_eq!(&b[80..83], b"END");
    }

    #[test]
    fn data_block_is_big_endian_and_padded() {
        // 3 floats = 12 bytes -> padded to 2880
        let d = data_block(&[1.0f32, -2.5, 3.25]);
        assert_eq!(d.len(), BLOCK);
        assert_eq!(&d[0..4], &1.0f32.to_be_bytes());
        assert_eq!(&d[4..8], &(-2.5f32).to_be_bytes());
        assert!(d[12..].iter().all(|&c| c == 0));
        // a data section that is already a 2880 multiple stays exact
        let big = data_block(&vec![1.0f32; 720]);
        assert_eq!(big.len(), BLOCK);
        assert_eq!(&big[0..4], &1.0f32.to_be_bytes());
    }

    #[test]
    fn written_file_round_trips() {
        let dir = std::env::temp_dir().join("ddfacet_fitsio_test");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("roundtrip.fits");
        let data: Vec<f32> = (0..6).map(|i| i as f32 * 1.5).collect();
        write_fits(&path, &cards(), &data).unwrap();

        let raw = std::fs::read(&path).unwrap();
        assert_eq!(raw.len(), 2 * BLOCK);
        // header records come back exactly
        assert_eq!(&raw[0..6], b"SIMPLE");
        assert_eq!(&raw[480..483], b"END");
        // the data block, big-endian (data = [0, 1.5, 3, 4.5, 6, 7.5])
        assert_eq!(&raw[BLOCK..BLOCK + 4], &0.0f32.to_be_bytes());
        assert_eq!(&raw[BLOCK + 4..BLOCK + 8], &1.5f32.to_be_bytes());
        assert_eq!(&raw[BLOCK + 20..BLOCK + 24], &7.5f32.to_be_bytes());
        std::fs::remove_file(&path).unwrap();
    }
}
