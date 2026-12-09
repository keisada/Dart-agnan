import 'dart:typed_data';

import 'board_photo.dart';
import 'detection_config.dart';

class BoardFrame {
  BoardFrame(
    this.signature,
    this._encode, {
    required this.isStable,
    this.cameraFrame,
  });

  final BoardSignature signature;
  final bool isStable;
  final String? cameraFrame;
  final Future<BoardPhoto> Function() _encode;
  BoardPhoto? _encoded;

  Future<BoardPhoto> photo() async => _encoded ??= await _encode();
}

class BoardSignature {
  BoardSignature(this._luma) : assert(_luma.isNotEmpty);

  final Uint8List _luma;

  double changeFrom(BoardSignature previous) {
    if (_luma.length != previous._luma.length) return 1;

    var brightnessDelta = 0;
    for (var i = 0; i < _luma.length; i++) {
      brightnessDelta += _luma[i] - previous._luma[i];
    }
    final exposureShift = (brightnessDelta / _luma.length).round();
    var changed = 0;
    for (var i = 0; i < _luma.length; i++) {
      if ((_luma[i] - previous._luma[i] - exposureShift).abs() >=
          DetectionConfig.luminanceDelta) {
        changed++;
      }
    }
    return changed / _luma.length;
  }
}

class BoardFrameStability {
  BoardSignature? _anchor;
  int _matchingSamples = 0;

  bool sample(BoardSignature signature) {
    final anchor = _anchor;
    if (anchor == null ||
        signature.changeFrom(anchor) >= DetectionConfig.stableDrift) {
      _anchor = signature;
      _matchingSamples = 1;
      return false;
    }
    return ++_matchingSamples >= DetectionConfig.stableSamples;
  }
}
