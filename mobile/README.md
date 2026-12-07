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

`10.0.2.2` wskazuje komputer z perspektywy emulatora Androida i jest adresem domyślnym. Na fizycznym telefonie w tej samej sieci Wi-Fi wpisz adres IP komputera, np. `http://192.168.1.20:8000`. Lokalny HTTP jest dostępny w kompilacji debug. Do wydania aplikacji użyj adresu HTTPS.

## Rozgrywka

1. W menu wybierz nową grę 301 lub 501 oraz opcję zakończenia na double.
2. Zrób zdjęcie pustej tarczy i wskaż **D20, D6, D3, D11** na zewnętrznej krawędzi pierścienia double. Wybierz oznaczenie, aby poprawić punkt.
3. Zostaw telefon w tej samej pozycji. Po każdym rzucie zrób zdjęcie, sprawdź wynik i zatwierdź go lub wpisz punkty ręcznie.
4. Po zatwierdzeniu zdjęcie po rzucie jest bazą następnego rzutu w kolejce. Po zmianie gracza wyjmij lotki i zrób nowe zdjęcie bazowe. Po zmianie ustawienia kamery wybierz ponowną kalibrację.

## Testy

```powershell
flutter analyze
flutter test
flutter test test/backend_integration_test.dart --dart-define=LIVE_API_TEST_URL=http://127.0.0.1:8000
```

Ostatni test wymaga działającego FastAPI i używa zdjęcia pustej tarczy z repozytorium oraz jego kopii ze sztucznie naniesioną zmianą. Potwierdza komunikację klienta z serwerem.
