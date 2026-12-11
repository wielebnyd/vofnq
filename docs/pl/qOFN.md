# qOFN — schodkowe skierowane liczby rozmyte w vofnq

[English version](../en/qOFN.md) · [Przewodnik](README.md)

**qOFN** to nazwa liczb rozmytych używanych w vofnq: K-poziomowe (schodkowe)
uogólnienie wektorowych skierowanych liczb rozmytych **vOFN** Zarzyckiego, Żaka
i Czerniaka. Nazwa „vOFN” w tym repozytorium oznacza wyłącznie klasyczny vOFN
z artykułu; wszystko, co liczy vofnq, to qOFN. W kodzie: klasa `QOFN`
(`StepVOFN` pozostaje jako alias zgodności).

Dokument ma trzy części: historia zmian od OFN do qOFN, podstawy matematyczne
i znaczenie dla rozwiązania.

---

## 1. Historia: od OFN przez vOFN do qOFN

| Etap | Kto, kiedy | Reprezentacja liczby | Co wniósł | Co zostało otwarte |
| --- | --- | --- | --- | --- |
| **OFN** | W. Kosiński, P. Prokopowicz, D. Ślęzak, ok. 2002–2003 | para funkcji `(f, g)` na [0, 1]: zbocze rosnące i opadające | uporządkowanie (kierunek), arytmetyka punktowa na funkcjach, przestrzeń liniowa: `A − A = 0`, brak narastania rozmycia | liczby „niewłaściwe”, reprezentacja funkcyjna trudna obliczeniowo |
| **vOFN** | H. Zarzycki, A. Żak, J. M. Czerniak, *Applied Sciences* 15(13):7427, 2025 | trapez `A[a, b, c, d]` jako dwa wektory `F_A`, `G_A` | reprezentacja skończona (4 liczby), arytmetyka po współrzędnych, rząd `S_A ∈ {−1, 0, 1}`, operator normalizacji kształtu (SNO), metryka porównań | tylko odcinek na zboczu, tylko liczby rzeczywiste |
| **qOFN (schodkowy)** | projekt vofnq, grudzień 2026 | `2K` współrzędnych na wspólnej siatce poziomów `μ_1 … μ_K` | kształt zbocza przez K punktów, współrzędne zespolone, zastosowanie do symulacji kwantowej | błędy niezależne między bramkami (patrz sekcja 3) |

### Zmiany wprowadzone w vofnq, krok po kroku

1. **Przejście od kąta do amplitudy.** Kąt bramki ma być rozmyty, a symulacja
   ma zachować liniowość mechaniki kwantowej. Arytmetyka vOFN po
   współrzędnych jest liniowa i ma odwrotność dodawania, więc nadaje się na
   amplitudy — w przeciwieństwie do klasycznej arytmetyki rozmytej, w której
   rozmycie rośnie przy każdym działaniu.
2. **K punktów zamiast 2 (schodki).** Trapez opisuje zbocze jednym odcinkiem.
   Wynik obwodu kwantowego zależy od kąta przez cos i sin, więc zbocze wyniku
   nie jest odcinkiem. qOFN opisuje każde zbocze K punktami na wspólnej siatce
   poziomów; K = 2 to dokładnie vOFN.
3. **Współrzędne zespolone.** Amplitudy są zespolone; reguły działań
   pozostają te same (po współrzędnych). Kształt (nośnik, rdzeń, kierunek,
   centroid) liczy się tylko dla qOFN rzeczywistych, np. prawdopodobieństw.
4. **Własne definicje pomocnicze:** normalizacja kształtu przez sortowanie
   współrzędnych (odpowiednik SNO, nie jego definicja z artykułu), kierunek
   `sign(ostatnia − pierwsza współrzędna)`, centroid łamanej.
5. **Trójkąt jako model dryfu** (po walidacji z Monte Carlo). Trapez
   z płaskim rdzeniem nie próbkuje okolicy wartości nominalnej; trójkąt
   (`QOFN.drift(θ, δ, G)`) tak.
6. **Rozpoznana granica i jej domknięcie.** Arytmetyka po współrzędnych
   opisuje błąd wspólny (dryf całego urządzenia). Błędy niezależne między
   bramkami dodaje `vofnq.independent`: poszerzenie każdego α-przekroju
   o sumę |∂P/∂θ_g|·δ_g (rozszerzenie Zadeha zlinearyzowanej odpowiedzi),
   z zachowaniem kierunku części wspólnej.

---

## 2. Podstawy matematyczne

### 2.1 Definicja

Niech `K ≥ 2` i niech siatka poziomów przynależności będzie wspólna:

```latex
\Lambda_K = \{\mu_1, \dots, \mu_K\}, \qquad \mu_k = \frac{k-1}{K-1}.
```

qOFN nad ciałem 𝔽 ∈ {ℝ, ℂ} to wektor

```latex
a = (F_1, \dots, F_K,\; G_K, \dots, G_1) \in \mathbb{F}^{2K},
```

gdzie `F_k` i `G_k` to punkty zbocza rosnącego i opadającego na poziomie `μ_k`.
qOFN rzeczywisty jest **właściwy**, gdy współrzędne są niemalejące w tym
układzie.

### 2.2 Związek z OFN i vOFN: próbkowanie

OFN to para funkcji `(f, g)` na [0, 1] z działaniami punktowymi. Odwzorowanie
próbkowania

```latex
E_K(f, g) = \big(f(\mu_1), \dots, f(\mu_K),\; g(\mu_K), \dots, g(\mu_1)\big)
```

zachowuje działania, bo działania OFN są punktowe:

```latex
E_K(A \circ B) = E_K(A) \circ E_K(B), \qquad \circ \in \{+, -, \cdot, /\}.
```

qOFN jest więc **dokładnym obrazem arytmetyki OFN na K poziomach**, a nie jej
przybliżeniem: wynik działania na qOFN to dokładnie próbki wyniku działania na
OFN. Dla K = 2 i zboczy liniowych dostajemy vOFN `[a, b, c, d]`.

### 2.3 Struktura algebraiczna

`(𝔽^{2K}, +, ·)` z działaniami po współrzędnych to iloczyn prosty 2K kopii 𝔽:

- przestrzeń liniowa i pierścień przemienny z jedynką `(1, …, 1)`;
- element odwracalny ⇔ żadna współrzędna nie jest zerem; istnieją dzielniki
  zera, więc dzielenie przez qOFN z zerową współrzędną jest niezdefiniowane
  (vofnq zgłasza błąd);
- `A − A = 0` dla każdego A (dziedziczone po OFN).

Działania na liczbach z różnych siatek nie mają sensu (j-ta współrzędna
musi leżeć na tym samym poziomie), dlatego siatka jest globalna.

### 2.4 Stan kwantowy z amplitudami qOFN

Stan n kubitów z amplitudami w ℂ^{2K} to element

```latex
\Psi \in \mathbb{C}^{2K} \otimes \mathcal{H}_n, \qquad \Psi = \sum_{j=1}^{2K} |j\rangle \otimes |\psi_j\rangle .
```

Bramka z rozmytym kątem `θ̃ = (θ_1, …, θ_{2K})` działa blokowo-diagonalnie:

```latex
\tilde U(\tilde\theta) = \sum_{j=1}^{2K} |j\rangle\langle j| \otimes U(\theta_j).
```

**Twierdzenie (rozkład na scenariusze).** Obwód z bramkami qOFN jest sumą prostą
2K zwykłych obwodów: `|ψ_j⟩` to stan zwykłego obwodu, w którym każda bramka
ma kąt `θ_j`. Wynika to z tego, że wszystkie `Ũ` są blokowo-diagonalne
w tej samej bazie `|j⟩`. Prawdopodobieństwo wyniku x to qOFN

```latex
P(x) = \big(|\langle x|\psi_1\rangle|^2, \dots, |\langle x|\psi_{2K}\rangle|^2\big).
```

Z twierdzenia wynika dokładność symulatora (każda współrzędna jest dokładnym
obwodem; testy porównują z Qiskitem) i jego koszt: 2K zwykłych przebiegów.

### 2.5 Interpretacja możliwościowa

Dla kąta `θ̃ = drift(θ, δ)` para `(F_k, G_k)` to końce α-przekroju na poziomie
`α = μ_k`. Jeśli prawdopodobieństwo wyniku jest **monotoniczną** funkcją kąta
na tym przekroju, to obraz przekroju jest wyznaczony przez obraz końców:

```latex
p\big([\theta_{F_k}, \theta_{G_k}]\big) = \big[\min(p(\theta_{F_k}), p(\theta_{G_k})),\; \max(\cdot)\big],
```

czyli qOFN wyniku jest **dokładnym** rozszerzeniem Zadeha. Gdy funkcja nie jest
monotoniczna, ekstremum wewnątrz przekroju nie jest widoczne — to wyjaśnia,
dlaczego trapez (bez punktów w rdzeniu) zaniża zakres, a trójkąt z większym K
domyka lukę.

Ponieważ wszystkie bramki używają tej samej współrzędnej j, scenariusze są
**komonotoniczne**: na poziomie k wszystkie kąty przesuwają się razem. To
model dryfu wspólnego. Błędy niezależne wymagałyby przekrojów iloczynu
kartezjańskiego wszystkich kątów, czyli `(2K)^G` kombinacji dla G bramek.

### 2.6 Wielkości pochodne

- **Kierunek:** `S = sign(a_{2K} − a_1)` z tolerancją; S = −1 oznacza, że wynik
  maleje, gdy parametry przechodzą od strony F do strony G.
- **Normalizacja:** posortowane współrzędne; z niej nośnik `[min, max]` i rdzeń
  `[a_(K), a_(K+1)]`.
- **Centroid:** środek ciężkości łamanej przez punkty `(x_i, μ_i)` po
  normalizacji, liczony w podwójnej precyzji.

### 2.7 Funkcje liniowe: energia QUBO

Energia QUBO `E(x) = Σ h_i x_i + Σ J_ij x_i x_j` jest liniowa względem
współczynników. Dla niezależnych błędów współczynników opisanych liczbami
rozmytymi rozszerzenie Zadeha funkcji liniowej liczy się dokładnie po
α-przekrojach:

```latex
E_\alpha = \Big[\sum_i \underline{c}_{i,\alpha}\, s_i,\; \sum_i \overline{c}_{i,\alpha}\, s_i\Big] \quad (\text{z uwzględnieniem znaków } s_i),
```

bez wykładniczej liczby kombinacji. Szerokość rośnie liniowo z liczbą
niezależnych błędów n, podczas gdy rozrzut probabilistyczny rośnie jak √n —
dlatego dla błędów losowych lepszy jest opis probabilistyczny, a qOFN zostaje
dla części systematycznej.

---

## 3. Znaczenie dla rozwiązania

| Własność qOFN | Co daje w vofnq | Potwierdzenie |
| --- | --- | --- |
| Arytmetyka po współrzędnych = obraz arytmetyki OFN | symulacja jest dokładna, nie przybliżona; każdą współrzędną da się sprawdzić zwykłym symulatorem | 81 testów, zgodność z Qiskit do 10⁻¹² |
| `A − A = 0`, brak narastania rozmycia | amplitudy mogą się znosić (interferencja) bez sztucznego poszerzania przedziałów | testy arytmetyki |
| 2K scenariuszy zamiast tysięcy losowań | profil wrażliwości wyniku w 4–32 przebiegach zamiast 4000 | walidacja: przy 24 kubitach ~260× szybciej niż Monte Carlo |
| K punktów na zboczu | kształt wyniku, a nie tylko jego krawędzie; zbieżność do zakresu Monte Carlo przy rosnącym K | trójkąt, K = 16: przekroczenie ≤ 0,0001 |
| Kierunek | informacja, czy wynik rośnie, czy maleje przy dryfie — niedostępna w chmurze punktów Monte Carlo | zgodność 100% przy δ ≤ 0,1 rad |
| Komonotoniczne scenariusze | dobry model dryfu kalibracji całego urządzenia (część systematyczna μ błędów D-Wave) | — |
| Arytmetyka po współrzędnych nie obejmuje błędów niezależnych | sama zaniża ich rozrzut 2–4×; `vofnq.independent` dodaje je jako symetryczne poszerzenie α-przekrojów (pierwszy rząd), zachowując kierunek części wspólnej; w narzędziu QUBO część losową opisuje rozkład Gaussa | pokrycie: sam dryf wspólny 65–83%, z `vofnq.independent` 100% dla δ ≤ 0,1 rad |

**Wniosek.** qOFN łączy dokładność zwykłego symulatora z tanią analizą
wrażliwości na błąd systematyczny. W narzędziu do QUBO qOFN opisuje część
systematyczną błędów sprzętu (gwarancja), a część losową opisuje model
probabilistyczny (realistyczny rozrzut).

## Literatura

- W. Kosiński, P. Prokopowicz, D. Ślęzak — model OFN (prace z lat 2002–2003);
  przegląd: P. Prokopowicz, J. Czerniak, D. Mikołajewski, Ł. Apiecionek,
  D. Ślęzak (red.), *Theory and Applications of Ordered Fuzzy Numbers*,
  Springer, 2017.
- H. Zarzycki, A. Żak, J. M. Czerniak, *A Novel Approach to the Vectorial
  Redefinition of Ordered Fuzzy Numbers for Improved Arithmetic and Directional
  Representation*, Applied Sciences 15(13):7427, 2025.
