import 'dart:convert';

import 'package:dart_agnan/features/camera/board_photo.dart';
import 'package:dart_agnan/features/camera/presentation/board_photo_view.dart';
import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  TestWidgetsFlutterBinding.ensureInitialized();

  test('calibration maps through the letterbox to the source pixels', () {
    const image = Size(4000, 2000);
    final bounds = containedPhotoBounds(image, const Size(400, 400));
    expect(bounds, const Rect.fromLTWH(0, 100, 400, 200));
    expect(photoPixelAt(const Offset(100, 99), bounds, image), isNull);
    expect(
      photoPixelAt(const Offset(100, 150), bounds, image),
      const Offset(1000, 500),
    );
    expect(photoPixelAt(const Offset(400, 200), bounds, image), isNull);
  });

  test('calibration also ignores horizontal margins for a portrait photo', () {
    const image = Size(2000, 4000);
    final bounds = containedPhotoBounds(image, const Size(400, 400));
    expect(bounds, const Rect.fromLTWH(100, 0, 200, 400));
    expect(photoPixelAt(const Offset(90, 100), bounds, image), isNull);
    expect(
      photoPixelAt(const Offset(200, 100), bounds, image),
      const Offset(1000, 1000),
    );
  });

  test(
    'JPEG EXIF orientation 6 swaps source axes without resampling the upload',
    () async {
      final bytes = base64Decode(
        '/9j/4AAQSkZJRgABAQAAAQABAAD/4QAiRXhpZgAATU0AKgAAAAgAAQESAAMAAAABAAYAAAAAAAD/'
        '2wBDAAgGBgcGBQgHBwcJCQgKDBQNDAsLDBkSEw8UHRofHh0aHBwgJC4nICIsIxwcKDcpLDAxNDQ0Hyc5PTgyPC4zNDL/'
        '2wBDAQkJCQwLDBgNDRgyIRwhMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjIyMjL/'
        'wAARCAAEAAgDASIAAhEBAxEB/8QAFQABAQAAAAAAAAAAAAAAAAAAAAf/xAAeEAABBAMAAwAAAAAAAAAAAAABAAIFEgMEIQYTFP/'
        'EABQBAQAAAAAAAAAAAAAAAAAAAAD/xAAUEQEAAAAAAAAAAAAAAAAAAAAA/9oADAMBAAIRAxEAPwC3wkJHeOQ+CJidf59HBb14rufWzi49cST0k9KIiD//2Q==',
      );
      final photo = await BoardPhoto.decode(bytes);
      expect(photo.size, const Size(4, 8));
      expect(photo.bytes, same(bytes));
    },
  );
}
