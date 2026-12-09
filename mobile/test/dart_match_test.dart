import 'package:dart_agnan/features/match/dart_match.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('changes players after three darts, including misses', () {
    final match = DartMatch(501, doubleOut: true);
    expect(match.record(const DartThrow(20)), TurnOutcome.continuing);
    expect(match.remainingFor(0), 501);
    expect(match.record(const DartThrow(0)), TurnOutcome.continuing);
    expect(match.remainingFor(0), 501);
    expect(match.record(const DartThrow(60)), TurnOutcome.nextPlayer);
    expect(match.player, 1);
    expect(match.dartsThrown, 0);
    expect(match.remainingFor(0), 421);
    expect(match.remainingFor(1), 501);
  });

  test('bust discards uncommitted points from earlier darts', () {
    final match = DartMatch(301, doubleOut: true);
    for (var i = 0; i < 3; i++) {
      match.record(const DartThrow(60));
    }
    for (var i = 0; i < 3; i++) {
      match.record(const DartThrow(0));
    }
    expect(match.remainingFor(0), 121);
    match.record(const DartThrow(60));
    expect(match.remainingFor(0), 121);
    expect(match.record(const DartThrow(60)), TurnOutcome.bust);
    expect(match.remainingFor(0), 121);
    expect(match.player, 1);
  });

  test('requires double out and accepts bull 50 as a finish', () {
    final match = DartMatch(50, doubleOut: true);
    expect(match.record(const DartThrow(50)), TurnOutcome.bust);
    expect(match.record(const DartThrow(50, isDouble: true)), TurnOutcome.won);
    expect(match.winner, 1);
    expect(match.remainingFor(1), 0);
    expect(() => match.record(const DartThrow(0)), throwsStateError);
  });

  test('straight out permits a single at exactly zero', () {
    final match = DartMatch(20, doubleOut: false);
    expect(match.record(const DartThrow(20)), TurnOutcome.won);
    expect(match.winner, 0);
    expect(DartThrow.isValidScore(59), isFalse);
  });
}
