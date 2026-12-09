import 'dart:typed_data';

import 'package:dart_agnan/features/camera/board_frame.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('uniform exposure changes leave the board signature unchanged', () {
    final before = BoardSignature(Uint8List(500)..fillRange(0, 250, 70));
    final after = BoardSignature(
      Uint8List(500)
        ..fillRange(0, 250, 105)
        ..fillRange(250, 500, 35),
    );

    expect(after.changeFrom(before), 0);
  });

  test('waits for three matching samples after a visible change', () {
    final sample = BoardFrameStability();
    final empty = BoardSignature(Uint8List(500));
    final dart = BoardSignature(Uint8List(500)..fillRange(0, 10, 90));

    expect(sample.sample(empty), isFalse);
    expect(sample.sample(empty), isFalse);
    expect(sample.sample(dart), isFalse);
    expect(sample.matchingSamples, 1);
    expect(sample.sample(dart), isFalse);
    expect(sample.matchingSamples, 2);
    expect(sample.sample(dart), isTrue);
    expect(sample.matchingSamples, 3);
  });

  test('small differences between frames do not block stability', () {
    final sample = BoardFrameStability();
    final board = BoardSignature(Uint8List(1000));
    final noise = BoardSignature(Uint8List(1000)..fillRange(0, 3, 25));

    expect(sample.sample(board), isFalse);
    expect(sample.sample(noise), isFalse);
    expect(sample.sample(board), isTrue);
  });
}
