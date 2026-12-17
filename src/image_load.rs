use std::io::ErrorKind;

use anyhow::anyhow;
use bytemuck::Pod;
use imbuf::{DynamicImage, DynamicImageChannel, Image, ImageChannel, PixelTypePrimitive};
use imbuf_tiff::LoadOptions;

/// Loads the first channel of an encoded image, which has one sample of type `T` per pixel.
///
/// Each page of a TIFF is a channel. Pages can have different sample types, so a single file can
/// e.g. contain a `f32` topology and a `u16` texture.
pub fn load_image<T: PixelTypePrimitive + Pod>(data: &[u8]) -> anyhow::Result<Image<T, 1>> {
    let image = decode(data)?;
    let Some(index) = image.iter().position(has_samples_of::<T>) else {
        let available: Vec<_> = image
            .iter()
            .map(|c| format!("{}x{}", c.pixel_elements(), c.type_hint()))
            .collect();
        return Err(anyhow!(
            "Unsupported image format: Expected a channel with 1x{} per pixel, got {}",
            type_hint::<T>(),
            available.join(", ")
        ));
    };
    let channel = image.into_iter().nth(index).expect("Index is in bounds");
    Ok(ImageChannel::<T>::try_from(channel)?.into())
}

fn decode(data: &[u8]) -> anyhow::Result<DynamicImage> {
    let mut options = LoadOptions::default();
    // The defaults reject large topologies
    options.decoding_buffer_size = usize::MAX;
    options.intermediate_buffer_size = usize::MAX;
    match imbuf_tiff::load_from_memory_with(data, &options) {
        // Not a TIFF or its samples require a conversion
        Err(tiff_error) if tiff_error.kind() == ErrorKind::Unsupported => {
            imbuf_image::load_from_memory(data)
                .map_err(|image_error| anyhow!("{image_error} ({tiff_error})"))
        }
        result => Ok(result?),
    }
}

/// The conversion into a typed channel only checks the memory layout, so it would reinterpret the
/// bits of e.g. `u32` samples as `f32`
fn has_samples_of<T: PixelTypePrimitive>(channel: &DynamicImageChannel) -> bool {
    channel.pixel_elements().get() == 1 && channel.type_hint() == type_hint::<T>()
}

fn type_hint<T: PixelTypePrimitive>() -> &'static str {
    let hint = const { &T::TYPE_HINT };
    std::str::from_utf8(hint)
        .expect("imbuf checks this at compile time")
        .trim_end_matches('\0')
}

#[cfg(test)]
mod test {
    use std::io::Cursor;

    use tiff::encoder::{TiffEncoder, colortype};

    use super::*;

    fn error<T: PixelTypePrimitive + Pod>(data: &[u8]) -> String {
        load_image::<T>(data).err().unwrap().to_string()
    }

    fn tiff(write: impl FnOnce(&mut TiffEncoder<&mut Cursor<Vec<u8>>>)) -> Vec<u8> {
        let mut data = Cursor::new(Vec::new());
        write(&mut TiffEncoder::new(&mut data).unwrap());
        data.into_inner()
    }

    #[test]
    fn test_selects_channel_by_type() {
        let data = tiff(|e| {
            e.write_image::<colortype::Gray32Float>(2, 1, &[0.5, -1.5])
                .unwrap();
            e.write_image::<colortype::Gray16>(1, 2, &[1, 2]).unwrap();
        });

        let topology = load_image::<f32>(&data).unwrap();
        assert_eq!(topology.buffer(), &[0.5, -1.5]);
        assert_eq!(topology.width().get(), 2);
        let texture = load_image::<u16>(&data).unwrap();
        assert_eq!(texture.buffer(), &[1, 2]);
        assert_eq!(texture.width().get(), 1);
    }

    #[test]
    fn test_rejects_other_type_of_same_size() {
        let data = tiff(|e| e.write_image::<colortype::Gray32>(1, 1, &[1]).unwrap());
        assert_eq!(
            error::<f32>(&data),
            "Unsupported image format: Expected a channel with 1xf32 per pixel, got 1xu32"
        );
        let data = tiff(|e| e.write_image::<colortype::GrayI16>(1, 1, &[-1]).unwrap());
        assert!(error::<u16>(&data).ends_with("got 1xi16"));
    }

    #[test]
    fn test_rejects_multiple_samples_per_pixel() {
        let data = tiff(|e| e.write_image::<colortype::RGB16>(1, 1, &[1, 2, 3]).unwrap());
        assert!(error::<u16>(&data).ends_with("got 3xu16"));
    }

    #[test]
    fn test_loads_png() {
        let mut data = Cursor::new(Vec::new());
        image::ImageBuffer::<image::Luma<u16>, _>::from_raw(2, 1, vec![1, 1000])
            .unwrap()
            .write_to(&mut data, image::ImageFormat::Png)
            .unwrap();
        let texture = load_image::<u16>(data.get_ref()).unwrap();
        assert_eq!(texture.buffer(), &[1, 1000]);
    }

    #[test]
    fn test_rejects_garbage() {
        assert!(error::<f32>(&[1, 2, 3]).contains("Not a TIFF"));
    }
}
