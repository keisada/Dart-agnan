import 'dart:typed_data';

import 'board_photo.dart';
import 'detection_config.dart';

class BoardFrame {
  BoardFrame(
    this.signature,
    this._encode, {
    required this.isStable,
    this.cameraFrame,
    this.sampleNumber,
    this.stableSampleCount,
    this.onCalibrated,
  });

  final BoardSignature signature;
  final bool isStable;
  final String? cameraFrame;
  final int? sampleNumber;
  final int? stableSampleCount;
  final Future<BoardPhoto> Function() _encode;
  final Future<void> Function()? onCalibrated;
  BoardPhoto? _encoded;

  String get logId => (sampleNumber ?? identityHashCode(this)).toString();

  Future<BoardPhoto> photo() async {
    if (_encoded case final BoardPhoto cached) {
      DetectionConfig.log('PNG', 'Klatka $logId jest już zakodowana.');
      return cached;
    }
    DetectionConfig.log('PNG', 'Początek kodowania klatki $logId.');
    try {
      final photo = await _encode().timeout(
        DetectionConfig.pngEncodingTimeout,
        onTimeout: () => throw const FormatException(
          'Kodowanie klatki PNG trwa zbyt długo.',
        ),
      );
      DetectionConfig.log(
        'PNG',
        'Koniec kodowania klatki $logId ${photo.width}×${photo.height}, ${photo.bytes.length} B.',
      );
      return _encoded = photo;
    } catch (error, stack) {
      DetectionConfig.log('PNG', 'Błąd klatki $logId: $error\n$stack');
      rethrow;
    }
  }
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
  double? _lastDrift;

  int get matchingSamples => _matchingSamples;
  double? get lastDrift => _lastDrift;

  bool sample(BoardSignature signature) {
    final anchor = _anchor;
    final drift = _lastDrift = anchor == null
        ? null
        : signature.changeFrom(anchor);
    if (drift == null || drift >= DetectionConfig.stableDrift) {
      _anchor = signature;
      _matchingSamples = 1;
      return false;
    }
    return ++_matchingSamples >= DetectionConfig.stableSamples;
  }
}
