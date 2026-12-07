import 'dart:async';
import 'dart:convert';
import 'dart:io';
import 'dart:typed_data';

import 'package:dart_agnan/dart_api.dart';
import 'package:dart_agnan/features/camera/board_photo.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';

void main() {
  final before = BoardPhoto(
    bytes: Uint8List.fromList([1, 2, 3]),
    width: 1080,
    height: 1920,
    subtype: 'jpeg',
  );
  final after = BoardPhoto(
    bytes: Uint8List.fromList([4, 5, 6]),
    width: 1080,
    height: 1920,
    subtype: 'png',
  );
  const points = [
    Offset(470, 498),
    Offset(861, 910),
    Offset(477, 1320),
    Offset(200, 922),
  ];

  test('calibration and scoring send the exact FastAPI form fields', () async {
    final client = MockClient((req) async {
      expect(req.method, 'POST');
      if (req.url.path == '/api/calibrate') {
        expect(req.headers['content-type'], contains('application/json'));
        expect(jsonDecode(req.body), {
          'imageWidth': 1080,
          'imageHeight': 1920,
          'points': [
            for (final p in points) {'x': p.dx, 'y': p.dy},
          ],
        });
        return http.Response(
          '{"success":true,"calibrationId":"saved-calibration"}',
          200,
        );
      }
      expect(req.url.path, '/api/score');
      expect(
        req.headers['content-type'],
        startsWith('multipart/form-data; boundary='),
      );
      final body = latin1.decode(req.bodyBytes);
      expect(body, contains('name="calibrationId"\r\n\r\nsaved-calibration'));
      expect(body, contains('name="before"; filename="before.jpg"'));
      expect(body, contains('name="after"; filename="after.png"'));
      expect(body, contains('content-type: image/jpeg'));
      expect(body, contains('content-type: image/png'));
      expect(body, contains(String.fromCharCodes(before.bytes)));
      expect(body, contains(String.fromCharCodes(after.bytes)));
      return http.Response(
        jsonEncode({
          'success': true,
          'calibrationId': 'saved-calibration',
          'detected': true,
          'detectionStatus': 'detected',
          'field': 'D20',
          'sector': 20,
          'multiplier': 2,
          'score': 40,
          'imageHit': {'x': 470, 'y': 498.5},
        }),
        200,
      );
    });
    final api = DartApi(baseUrl: 'http://example.test/', client: client);
    addTearDown(api.close);

    final calibration = await api.calibrate(before, points);
    final result = await api.score(
      calibration: calibration,
      before: before,
      after: after,
    );
    expect(result.score, 40);
    expect(result.sector, '20');
    expect(result.isDouble, isTrue);
    expect(result.imageHit, const Offset(470, 498.5));
  });

  test(
    'noNewDart and uncertain have no score, unlike a detected miss',
    () async {
      final responses = ['noNewDart', 'uncertain', 'detected'].iterator;
      final api = DartApi(
        client: MockClient((_) async {
          responses.moveNext();
          final status = responses.current;
          final detected = status == 'detected';
          return http.Response(
            jsonEncode({
              'success': true,
              'calibrationId': 'cal',
              'detected': detected,
              'detectionStatus': status,
              'detectionReason': detected ? null : 'tipNotLocalized',
              'field': detected ? 'MISS' : null,
              'sector': detected ? 0 : null,
              'multiplier': detected ? 0 : null,
              'score': detected ? 0 : null,
            }),
            200,
          );
        }),
      );
      addTearDown(api.close);
      final cal = BoardCalibration('cal', before);
      for (final (status, score) in [
        ('noNewDart', null),
        ('uncertain', null),
        ('detected', 0),
      ]) {
        final result = await api.score(
          calibration: cal,
          before: before,
          after: after,
        );
        expect(result.status, status);
        expect(result.score, score);
      }
    },
  );

  test('preserves the error returned by FastAPI', () async {
    final api = DartApi(
      client: MockClient(
        (_) async =>
            http.Response('{"detail":"Nie znaleziono kalibracji"}', 404),
      ),
    );
    addTearDown(api.close);
    await expectLater(
      api.calibrate(before, points),
      throwsA(
        isA<DartApiException>()
            .having((error) => error.statusCode, 'statusCode', 404)
            .having(
              (error) => error.message,
              'message',
              'Nie znaleziono kalibracji',
            ),
      ),
    );
  });

  test('reports network faults and timeouts', () async {
    final offline = DartApi(
      client: MockClient((_) async => throw const SocketException('offline')),
    );
    final delayed = Completer<http.Response>();
    final slow = DartApi(
      client: MockClient((_) => delayed.future),
      timeout: const Duration(milliseconds: 5),
    );
    addTearDown(offline.close);
    addTearDown(slow.close);
    await expectLater(
      offline.calibrate(before, points),
      throwsA(
        isA<DartApiException>().having(
          (error) => error.message,
          'message',
          contains('Brak połączenia'),
        ),
      ),
    );
    await expectLater(
      slow.calibrate(before, points),
      throwsA(
        isA<DartApiException>().having(
          (error) => error.message,
          'message',
          contains('zbyt długo'),
        ),
      ),
    );
    delayed.complete(http.Response('{}', 200));
  });
}
