class DartThrow {
  const DartThrow(this.points, {this.isDouble = false});

  final int points;
  final bool isDouble;

  static bool canBeDouble(int points) =>
      points == 50 || (points >= 2 && points <= 40 && points.isEven);

  static bool isValidScore(int points) =>
      points >= 0 &&
      (points <= 20 ||
          points == 25 ||
          points == 50 ||
          (points <= 40 && points.isEven) ||
          (points <= 60 && points % 3 == 0));
}

enum TurnOutcome { continuing, nextPlayer, bust, won }

class DartMatch {
  DartMatch(int startingScore, {required this.doubleOut})
    : _remaining = [startingScore, startingScore];

  final bool doubleOut;
  final List<int> _remaining;
  int _player = 0;
  int _dartsThrown = 0;
  int _turnPoints = 0;
  int? _winner;

  int get player => _player;
  int get dartsThrown => _dartsThrown;
  int? get winner => _winner;
  int remainingFor(int player) => _remaining[player];

  TurnOutcome record(DartThrow dart) {
    if (_winner != null) throw StateError('Mecz jest zakończony.');
    if (!DartThrow.isValidScore(dart.points) ||
        (dart.isDouble && !DartThrow.canBeDouble(dart.points))) {
      throw ArgumentError.value(
        dart.points,
        'points',
        'Nieprawidłowy wynik lotki.',
      );
    }

    final remaining = _remaining[_player] - _turnPoints - dart.points;
    if (remaining < 0 ||
        (doubleOut && (remaining == 1 || (remaining == 0 && !dart.isDouble)))) {
      _advance();
      return TurnOutcome.bust;
    }
    if (remaining == 0) {
      _remaining[_player] = 0;
      _winner = _player;
      return TurnOutcome.won;
    }
    _turnPoints += dart.points;
    _dartsThrown++;
    if (_dartsThrown == 3) {
      _remaining[_player] = remaining;
      _advance();
      return TurnOutcome.nextPlayer;
    }
    return TurnOutcome.continuing;
  }

  void _advance() {
    _player = 1 - _player;
    _dartsThrown = 0;
    _turnPoints = 0;
  }
}
