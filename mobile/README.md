# Dart-Agnan na Androidzie

Uruchom FastAPI z katalogu głównego repozytorium.

```powershell
python -m pip install -r requirements.txt
python -m uvicorn app.main:app --app-dir Backend --host 0.0.0.0 --port 8000
```

W drugim terminalu przejdź do katalogu `mobile`.

```powershell
flutter pub get
flutter devices
flutter run --dart-define=API_BASE_URL=http://10.0.2.2:8000
```

`10.0.2.2` wskazuje komputer z perspektywy emulatora Androida. Na fizycznym telefonie w tej samej sieci Wi-Fi podaj adres IP komputera przez `API_BASE_URL`, np. `http://192.168.1.20:8000`. Lokalny HTTP jest dostępny w kompilacji debug. Do wydania aplikacji użyj adresu HTTPS.

## Rozgrywka

1. W menu wybierz nową grę 301 lub 501 oraz opcję zakończenia na double.
2. Ustaw pustą tarczę w podglądzie, wybierz **Zrób zdjęcie do kalibracji** i wskaż **D20, D6, D3, D11** na zewnętrznej krawędzi pierścienia double.
3. Zostaw telefon w tej samej pozycji. Aplikacja po ustaniu ruchu wysyła trzy kolejne klatki. Wiarygodne trafienie zmienia licznik lotek, a punkty zapisują się po trzecim rzucie. Bust lub wygrana kończą kolejkę wcześniej.
4. Po zmianie gracza wyjmij lotki. Aplikacja sprawdzi, czy obraz wrócił do stanu pustej tarczy. Dla lotki poza kadrem wybierz **Dodaj pudło**. Przy niejednoznacznym wskazaniu aplikacja sprawdza następne klatki. Później możesz ponowić analizę, sprawdzić oznaczony grot, wpisać punkty ręcznie albo pominąć zmianę.
5. Jeśli pojawi się komunikat o przesunięciu kamery lub zmianie strumienia, ustaw z powrotem pustą tarczę w kadrze i wybierz **Kalibruj ponownie**.

## Diagnostyka obrazu

Kalibracja i mecz używają klatek jednego strumienia. Podgląd pokazuje pełny kadr, a punkty kalibracji zapisują się w pikselach nieruchomej klatki PNG. API zapisuje homografię do tarczy 1000×1000 i kotwiczy kolejne klatki w oryginalnym obrazie kalibracyjnym. Obraz referencyjny do porównania zmienia się po zaliczeniu rzutu. Wyjście sieci 512×512 ma jawne przeliczenie środków pikseli do układu tarczy. `hit` oznacza punkt w tym układzie, a `imageHit` punkt na konkretnej przesłanej klatce.

Włącz zapisy diagnostyczne przed uruchomieniem backendu.

```powershell
$env:DART_DEBUG_DIR = 'C:\Dart-agnan\vision-debug'
.\Backend\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir Backend --host 0.0.0.0 --port 8000
```

Każda analiza tworzy osobny katalog z obrazem kalibracyjnym, obrazem przed rzutem, przesłanymi klatkami, normalizacjami, obrazem różnicowym i maską. Nakładki i pliki JSON pokazują kontury, oś, kandydatów, wynik, macierze transformacji, parametry strumienia, confidence i powody odrzuceń. Confidence jest wynikiem rankingu, wyrażonym w skali 0–1. Zapisy zawierają pełny kadr kamery. W trybie domyślnym katalogi diagnostyczne nie powstają.

### Odtwarzanie bez serwera

Uruchom z katalogu `Backend`. Podaj JSON odpowiadający pozycji kamery i rozdzielczości obrazu. Dla drugiej lub trzeciej lotki podaj oryginalną klatkę pustej tarczy przez `--reference`.

```powershell
.\.venv\Scripts\python.exe replay_darts.py --calibration data\calibrations\ID.json --reference empty.png --before before.png --after after-1.png --after after-2.png --after after-3.png --debug-dir vision-debug
.\.venv\Scripts\python.exe replay_darts.py --calibration data\calibrations\ID.json --video turn.mp4 --debug-dir vision-debug
```

Wideo bez `--reference` zaczyna się od pustej tarczy. Klatki powinny mieć tę samą orientację, rozdzielczość i kadr co obraz kalibracyjny. Wyniki wideo są wypisywane jako kolejne obiekty JSON.

## Testy

```powershell
flutter analyze
flutter test
flutter test test/backend_integration_test.dart --dart-define=LIVE_API_TEST_URL=http://127.0.0.1:8000
```

Ostatni test wymaga działającego FastAPI i używa zdjęcia pustej tarczy z repozytorium oraz jego kopii ze sztucznie naniesioną zmianą. Potwierdza komunikację klienta z serwerem.
