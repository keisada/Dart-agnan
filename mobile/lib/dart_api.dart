import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:ui';

import 'package:http/http.dart' as http;

import 'features/camera/board_photo.dart';
import 'features/camera/detection_config.dart';
import 'features/camera/frame_geometry.dart';

class DartApiException implements Exception {
  const DartApiException(this.message, {this.statusCode});

  final String message;
  final int? statusCode;

  @override
  String toString() => message;
}

class BoardCalibration {
  const BoardCalibration(this.id, this.photo);

  final String id;
  final BoardPhoto photo;
}

enum BoardClearStatus { empty, occupied, uncertain }

class ThrowAnalysis {
  const ThrowAnalysis({
    required this.status,
    required this.reason,
    required this.score,
    required this.field,
    required this.sector,
    required this.multiplier,
    required this.imageHit,
    this.boardHit,
    this.peakStrength,
    this.confidence,
    this.confirmedFrames = 0,
    this.tipSource,
  });

  final String status;
  final String? reason;
  final int? score;
  final String? field;
  final String? sector;
  final int? multiplier;
  final Offset? imageHit;
  final Offset? boardHit;
  final double? peakStrength;
  final double? confidence;
  final int confirmedFrames;
  final String? tipSource;

  bool get isDouble => multiplier == 2;

  factory ThrowAnalysis.fromJson(
    Map<String, dynamic> json,
    String calibrationId,
  ) {
    if (json
        case {
          'success': true,
          'calibrationId': final String id,
          'detected': final bool detected,
          'detectionStatus': final String status,
        }
        when id == calibrationId && detected == (status == 'detected')) {
      final score = json['score'];
      final sector = json['sector'];
      final multiplier = json['multiplier'];
      final field = json['field'];
      if (detected && score is int && score >= 0 && score <= 60) {
        final peak = json['peakStrength'];
        final confidence = json['confidence'];
        final votes = json['confirmedFrames'];
        return ThrowAnalysis(
          status: status,
          reason: null,
          score: score,
          field: field is String ? field : null,
          sector: sector is int || sector == 'BULL' ? sector.toString() : null,
          multiplier: multiplier is int ? multiplier : null,
          imageHit: _readHit(json['imageHit']),
          boardHit: _readHit(json['hit']),
          peakStrength: peak is num && peak.isFinite ? peak.toDouble() : null,
          confidence: confidence is num && confidence.isFinite
              ? confidence.toDouble()
              : null,
          confirmedFrames: votes is int ? votes : 0,
          tipSource: switch (json['tipSource']) {
            'geometry' => 'geometry',
            'model' => 'model',
            _ => null,
          },
        );
      }
      if ((status == 'noNewDart' || status == 'uncertain') && score == null) {
        final reason = json['detectionReason'];
        return ThrowAnalysis(
          status: status,
          reason: reason is String ? reason : null,
          score: null,
          field: null,
          sector: null,
          multiplier: null,
          imageHit: null,
        );
      }
    }
    throw const DartApiException('Serwer zwrócił nieprawidłowy wynik rzutu.');
  }

  static Offset? _readHit(Object? data) => switch (data) {
    {'x': final num x, 'y': final num y} when x.isFinite && y.isFinite =>
      Offset(x.toDouble(), y.toDouble()),
    _ => null,
  };
}

class DartApi {
  DartApi({
    this.baseUrl = const String.fromEnvironment(
      'API_BASE_URL',
      defaultValue: 'http://192.168.0.101:8000',
    ),
    http.Client? client,
    this.timeout = const Duration(seconds: 60),
  }) : _client = client ?? http.Client();

  final String baseUrl;
  final Duration timeout;
  final http.Client _client;

  Uri _endpoint(String endpoint) {
    final base = Uri.tryParse(baseUrl.trim());
    if (base == null ||
        !{'http', 'https'}.contains(base.scheme) ||
        base.host.isEmpty ||
        base.hasQuery ||
        base.hasFragment) {
      throw DartApiException('Nieprawidłowy adres API: "$baseUrl"');
    }
    final path = base.path.replaceFirst(RegExp(r'/+$'), '');
    return base.replace(path: '$path/api/$endpoint');
  }

  Future<BoardCalibration> calibrate(
    BoardPhoto photo,
    List<Offset> points,
  ) async {
    final result = await _send((abort) {
      return http.AbortableRequest(
          'POST',
          _endpoint('calibrate'),
          abortTrigger: abort,
        )
        ..headers['Content-Type'] = 'application/json; charset=utf-8'
        ..body = jsonEncode({
          'imageWidth': photo.width,
          'imageHeight': photo.height,
          if (photo.cameraFrame case final String source) 'cameraFrame': source,
          'points': [
            for (final point in points) {'x': point.dx, 'y': point.dy},
          ],
        });
    });
    if (result case {'success': true, 'calibrationId': final String id}
        when id.isNotEmpty) {
      return BoardCalibration(id, photo);
    }
    throw const DartApiException(
      'Serwer nie zwrócił identyfikatora kalibracji.',
    );
  }

  Future<ThrowAnalysis> score({
    required BoardCalibration calibration,
    required BoardPhoto before,
    required BoardPhoto after,
  }) async {
    final expected = calibration.photo;
    DetectionConfig.log(
      'api.score',
      'Kalibracja ${expected.width}×${expected.height}, before ${before.width}×${before.height}, '
          'after ${after.width}×${after.height}.',
    );
    _validateGeometry(expected, before, 'api.score', 'before');
    _validateGeometry(expected, after, 'api.score', 'after');
    final result = await _send((abort) {
      final request = http.AbortableMultipartRequest(
        'POST',
        _endpoint('score'),
        abortTrigger: abort,
      )..fields['calibrationId'] = calibration.id;
      if (after.cameraFrame case final String source) {
        request.fields['cameraFrame'] = source;
      }
      for (final (name, photo) in [
        ('before', before),
        ('after', after),
        if (!identical(before, calibration.photo))
          ('reference', calibration.photo),
      ]) {
        request.files.add(_photoPart(name, photo, 'api.score'));
      }
      DetectionConfig.log(
        'api.score',
        'Multipart gotowy, pola plików: ${request.files.map((file) => file.field).join(', ')}.',
      );
      return request;
    });
    return ThrowAnalysis.fromJson(result, calibration.id);
  }

  Future<({BoardClearStatus status, String reason})> checkClear({
    required BoardCalibration calibration,
    required BoardPhoto current,
  }) async {
    _validateGeometry(calibration.photo, current, 'api.clear', 'current');
    final result = await _send((abort) {
      final request = http.AbortableMultipartRequest(
        'POST',
        _endpoint('check-clear'),
        abortTrigger: abort,
      )..fields['calibrationId'] = calibration.id;
      if (current.cameraFrame case final String source) {
        request.fields['cameraFrame'] = source;
      }
      request.files.addAll([
        _photoPart('reference', calibration.photo, 'api.clear'),
        _photoPart('current', current, 'api.clear'),
      ]);
      return request;
    });
    if (result
        case {
          'success': true,
          'calibrationId': final String id,
          'boardStatus': final String boardStatus,
          'reason': final String reason,
        }
        when id == calibration.id) {
      for (final status in BoardClearStatus.values) {
        if (status.name == boardStatus) return (status: status, reason: reason);
      }
    }
    throw const DartApiException('Serwer zwrócił nieprawidłowy stan tarczy.');
  }

  void _validateGeometry(
    BoardPhoto expected,
    BoardPhoto photo,
    String step,
    String field,
  ) {
    if (photo.size != expected.size) {
      final difference =
          'oczekiwano ${expected.width}×${expected.height}, otrzymano ${photo.width}×${photo.height}';
      DetectionConfig.log(step, '$field: $difference.');
      throw DartApiException(
        'Rozdzielczość zdjęć różni się od kalibracji ($difference).',
      );
    }
    final differences = cameraGeometryDifferences(
      expected.cameraFrame,
      photo.cameraFrame,
    );
    if (differences.isNotEmpty) {
      final detail = differences.join('; ');
      DetectionConfig.log(step, '$field: $detail.');
      throw DartApiException(
        'Klatka ma inną geometrię kamery ($detail).',
        statusCode: 409,
      );
    }
  }

  http.MultipartFile _photoPart(String name, BoardPhoto photo, String step) {
    if (photo.bytes.length > 15 * 1024 * 1024) {
      DetectionConfig.log(step, 'Bez POST: pole $name przekracza limit 15 MB.');
      throw const DartApiException('Rozmiar zdjęcia przekracza 15 MB.');
    }
    return http.MultipartFile.fromBytes(
      name,
      photo.bytes,
      filename: '$name.${photo.subtype == 'jpeg' ? 'jpg' : 'png'}',
      contentType: http.MediaType('image', photo.subtype),
    );
  }

  Future<Map<String, dynamic>> _send(
    http.BaseRequest Function(Future<void>) build,
  ) async {
    final abort = Completer<void>();
    try {
      final request = build(abort.future);
      DetectionConfig.log(
        'http',
        'Wysyłam ${request.method} ${request.url.host}:${request.url.port}${request.url.path}.',
      );
      final response = await _client
          .send(request)
          .then(http.Response.fromStream)
          .timeout(timeout);
      DetectionConfig.log(
        'http',
        'Odpowiedź ${response.statusCode} dla ${request.method} ${request.url.path}.',
      );
      Object? data;
      try {
        data = jsonDecode(utf8.decode(response.bodyBytes));
      } on FormatException {
        // HTTP errors from proxies can have a plain text or HTML body.
      }
      if (response.statusCode < 200 || response.statusCode >= 300) {
        final message = switch (data) {
          {'detail': final String detail} => detail,
          {'detail': [{'msg': final String detail}, ...]} => detail,
          _ => 'Błąd serwera (HTTP ${response.statusCode}).',
        };
        throw DartApiException(message, statusCode: response.statusCode);
      }
      if (data is Map<String, dynamic>) return data;
      throw const DartApiException('Serwer zwrócił nieprawidłową odpowiedź.');
    } on TimeoutException catch (error, stack) {
      DetectionConfig.log('http', 'Limit czasu: $error\n$stack');
      abort.complete();
      throw const DartApiException(
        'Serwer odpowiada zbyt długo. Spróbuj ponownie.',
      );
    } on IOException catch (error, stack) {
      DetectionConfig.log('http', 'Błąd połączenia: $error\n$stack');
      throw const DartApiException(
        'Brak połączenia z serwerem. Sprawdź adres i sieć.',
      );
    } on http.ClientException catch (error, stack) {
      DetectionConfig.log('http', 'Błąd klienta: $error\n$stack');
      throw const DartApiException(
        'Nie udało się połączyć z serwerem. Sprawdź adres i sieć.',
      );
    }
  }

  void close() => _client.close();
}
