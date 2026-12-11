# Contributing / Współtworzenie

Thank you for your interest! / Dziękujemy za zainteresowanie!

1. Open an issue first for larger changes. / Przy większych zmianach najpierw zgłoś issue.
2. Fork, create a branch, add tests. / Utwórz fork i gałąź, dodaj testy.
3. Every new feature needs a test; numerical features need an oracle (Qiskit, brute
   force or an analytic value). / Każda nowa funkcja wymaga testu; funkcje numeryczne —
   wyroczni (Qiskit, brute force albo wartość analityczna).
4. Run the suite before opening a pull request: / Przed pull requestem uruchom testy:

   ```bash
   pip install -e ".[test,qubo]"
   pytest
   ```

5. Keep the documentation bilingual where it exists in both languages (`docs/en`,
   `docs/pl`). / Zachowaj dwujęzyczność dokumentacji.
6. Do not commit data you are not allowed to publish. / Nie dodawaj danych, których nie
   wolno publikować.

By contributing you agree that your contribution is licensed under the MIT License. /
Wnosząc wkład, zgadzasz się na jego licencjonowanie na zasadach MIT.

Please follow the [Code of Conduct](CODE_OF_CONDUCT.md). / Prosimy o przestrzeganie
[Kodeksu postępowania](CODE_OF_CONDUCT.md).
