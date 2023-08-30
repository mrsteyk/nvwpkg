use std::io::{Cursor, Read};
use byteorder::{ReadBytesExt, LittleEndian};

use aes::{*, cipher::{KeyIvInit, BlockDecryptMut}};
use cbc::{Decryptor, Encryptor};

const XOR_BYTES: [u8; 32] = [
    0x12, 0xD5, 0x12, 0x30, 0xF1, 0x08, 0xCC, 0x57, 0x54, 0x77, 
  0x8F, 0x99, 0x6A, 0x10, 0x73, 0x2F, 0x4F, 0x8B, 0x7B, 0x33, 
  0x3F, 0xEB, 0xF1, 0x30, 0x3B, 0xDC, 0xC4, 0x0C, 0x35, 0xAB, 
  0x73, 0x91
];

fn get_key() -> [u8; 32] {
// fn get_key() -> Vec<u8> {
    // (0u8..32).zip(XOR_BYTES.iter()).map(|(x, &y)| (x+109)^y).collect()
    let mut ret = [0u8; 32];

    // let mut cnt = 0;
    for i in 0..32 {
        ret[i] = (i as u8 + 109)^XOR_BYTES[i];
    }

    ret
}

#[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
struct NvnnBlock {
    pub unk8: u32,

    pub unk_stack: u32,

    pub unk0: u32,
    pub unk4: u32,
    pub unkC: u32,
    pub unk10: u32,

    pub next_size: u32,
}

fn main() {
    let fp = std::env::args().skip(1).next().unwrap();
    let f = std::fs::read(fp).unwrap();
    let mut c = Cursor::new(f);

    let first_block = NvnnBlock {
        unk8: c.read_u32::<LittleEndian>().unwrap(),
        unk_stack: c.read_u32::<LittleEndian>().unwrap(),
        unk0: c.read_u32::<LittleEndian>().unwrap(),
        unk4: c.read_u32::<LittleEndian>().unwrap(),
        unkC: c.read_u32::<LittleEndian>().unwrap(),
        unk10: c.read_u32::<LittleEndian>().unwrap(),
        next_size: c.read_u32::<LittleEndian>().unwrap(),
    };

    println!("first_block: {:#?}", first_block);

    let mut idk =  vec![0u8; first_block.next_size as usize];
    c.read_exact(&mut idk).unwrap();

    let key = get_key();
    let mut iv = [0u8; 16];
    c.read_exact(&mut iv).unwrap();

    let offp_cnt = c.read_u32::<LittleEndian>().unwrap();
    let offp = (0..offp_cnt).map(|_| (c.read_u32::<LittleEndian>().unwrap(), c.read_u32::<LittleEndian>().unwrap())).collect::<Vec<_>>();
    println!("offp: {:#X?}", offp);

    debug_assert_eq!(offp[0].0, 0);

    println!("Curr pos: {:X}", c.position());

    let decryptor = Decryptor::<Aes256>::new(&key.into(), &iv.into());
    let mut inb = vec![0u8; offp[0].1 as usize];
    c.read_exact(&mut inb).unwrap();
    let out = decryptor.decrypt_padded_vec_mut::<aes::cipher::block_padding::Pkcs7>(&inb).unwrap();
    println!("Decrypted: {:X} bytes", out.len());
    std::fs::write("./decrypted.denoiser.wpkg", &out).unwrap();

    if offp.len() > 1 {
        let decryptor = Decryptor::<Aes256>::new(&key.into(), &iv.into());
        let mut inb = vec![0u8; offp[1].1 as usize];
        c.read_exact(&mut inb).unwrap();
        let out = decryptor.decrypt_padded_vec_mut::<aes::cipher::block_padding::Pkcs7>(&inb).unwrap();
        println!("Decrypted: {:X} bytes", out.len());
        std::fs::write("./decrypted.denoiser.wpkg.mdlv", &out).unwrap();
    }
}
