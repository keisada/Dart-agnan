import 'dart:typed_data';
import 'dart:ui' as ui;

class BoardPhoto {
  const BoardPhoto({
    required this.bytes,
    required this.width,
    required this.height,
    required this.subtype,
    this.cameraFrame,
  });

  final Uint8List bytes;
  final int width;
  final int height;
  final String subtype;
  final String? cameraFrame;

  ui.Size get size => ui.Size(width.toDouble(), height.toDouble());

  static Future<BoardPhoto> decode(Uint8List bytes) async {
    final subtype = switch (bytes) {
      [0xff, 0xd8, 0xff, ...] => 'jpeg',
      [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, ...] => 'png',
      _ => throw const FormatException('Wybierz zdjęcie JPG lub PNG.'),
    };

    // Measure the same decoded orientation used by the preview. The API also
    // applies JPEG EXIF orientation when decoding the original bytes.
    final codec = await ui.instantiateImageCodec(bytes);
    try {
      final image = (await codec.getNextFrame()).image;
      try {
        return BoardPhoto(
          bytes: bytes,
          width: image.width,
          height: image.height,
          subtype: subtype,
        );
      } finally {
        image.dispose();
      }
    } finally {
      codec.dispose();
    }
  }
}
