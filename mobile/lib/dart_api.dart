import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:ui';

import 'package:http/http.dart' as http;

import 'features/camera/board_photo.dart';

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

class ThrowAnalysis {
  const ThrowAnalysis({
    required this.status,
    required this.reason,
    required this.score,
    required this.field,
    required this.sector,
    required this.multiplier,
    required this.imageHit,
    this.tipSource,
  });

  final String status;
  final String? reason;
  final int? score;
  final String? field;
  final String? sector;
  final int? multiplier;
  final Offset? imageHit;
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
        final imageHit = switch (json['imageHit']) {
          {'x': final num x, 'y': final num y} => Offset(
            x.toDouble(),
            y.toDouble(),
          ),
          _ => null,
        };
        return ThrowAnalysis(
          status: status,
          reason: null,
          score: score,
          field: field is String ? field : null,
          sector: sector is int || sector == 'BULL' ? sector.toString() : null,
          multiplier: multiplier is int ? multiplier : null,
          imageHit: imageHit,
          tipSource: json['tipSource'] == 'geometry' ? 'geometry' : null,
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
}

class DartApi {
  DartApi({
    this.baseUrl = const String.fromEnvironment(
      'API_BASE_URL',
      defaultValue: 'http://10.0.2.2:8000',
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
      throw const DartApiException('Ustaw prawidłowy adres API_BASE_URL.');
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
    if (before.size != calibration.photo.size ||
        after.size != calibration.photo.size) {
      throw const DartApiException(
        'Rozdzielczość zdjęć różni się od kalibracji. Ponów zdjęcie lub kalibrację.',
      );
    }
    final result = await _send((abort) {
      final request = http.AbortableMultipartRequest(
        'POST',
        _endpoint('score'),
        abortTrigger: abort,
      )..fields['calibrationId'] = calibration.id;
      for (final (name, photo) in [
        ('before', before),
        ('after', after),
        if (!identical(before, calibration.photo))
          ('reference', calibration.photo),
      ]) {
        if (photo.bytes.length > 15 * 1024 * 1024) {
          throw const DartApiException('Rozmiar zdjęcia przekracza 15 MB.');
        }
        request.files.add(
          http.MultipartFile.fromBytes(
            name,
            photo.bytes,
            filename: '$name.${photo.subtype == 'jpeg' ? 'jpg' : 'png'}',
            contentType: http.MediaType('image', photo.subtype),
          ),
        );
      }
      return request;
    });
    return ThrowAnalysis.fromJson(result, calibration.id);
  }

  Future<Map<String, dynamic>> _send(
    http.BaseRequest Function(Future<void>) build,
  ) async {
    final abort = Completer<void>();
    try {
      final response = await _client
          .send(build(abort.future))
          .then(http.Response.fromStream)
          .timeout(timeout);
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
    } on TimeoutException {
      abort.complete();
      throw const DartApiException(
        'Serwer odpowiada zbyt długo. Spróbuj ponownie.',
      );
    } on IOException {
      throw const DartApiException(
        'Brak połączenia z serwerem. Sprawdź adres i sieć.',
      );
    } on http.ClientException {
      throw const DartApiException(
        'Nie udało się połączyć z serwerem. Sprawdź adres i sieć.',
      );
    }
  }

  void close() => _client.close();
}
