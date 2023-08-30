use std::io::{Cursor, Read};
use byteorder::{ReadBytesExt, LittleEndian};

fn main() {
    let fp = std::env::args().skip(1).next().unwrap();
    let f = std::fs::read(fp).unwrap();
    let mut c = Cursor::new(f);

    const SIGNATURE: &[u8; 0xA] = b"weights_v0";
    let mut sig = [0u8; SIGNATURE.len()];
    c.read_exact(&mut sig).unwrap();
    println!("sig: {:?}", sig);
    debug_assert_eq!(&sig, SIGNATURE);

    println!();

    let mut hmap = std::collections::HashMap::new();

    while let Ok(string_size) = c.read_u32::<LittleEndian>() {
        let mut name = vec![0u8; string_size as usize];
        c.read_exact(&mut name).unwrap();
        let name_str = std::str::from_utf8(&name).unwrap().to_string();
        let weight_size = c.read_u32::<LittleEndian>().unwrap() as usize;
        println!("Name: {:?}|{}", name_str, weight_size);

        let mut weight = vec![0f32; weight_size];
        for i in weight.iter_mut() {
            *i = c.read_f32::<LittleEndian>().unwrap();
        }
        
        hmap.insert(name_str, weight);
        // break;
    }

    println!("\n{{");

    // I forgot what I wanted to do...
    let mut outbin = std::vec::Vec::new();
    for (k, v) in hmap.iter() {
        let cur_pos = outbin.len();
        for e in v {
            outbin.extend_from_slice(&e.to_le_bytes());
        }

        println!("'{}': ({}, {}),", k, cur_pos, cur_pos/4);
    }
    println!("}}");
    std::fs::write("weights.raw", &outbin).unwrap();

}
