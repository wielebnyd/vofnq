# qOFN — schodkowe skierowane liczby rozmyte w vofnq

[English version](../en/qOFN.md) · [Przewodnik](README.md)

**qOFN** to nazwa liczb rozmytych używanych w vofnq: K-poziomowe (schodkowe)
uogólnienie wektorowych skierowanych liczb rozmytych **vOFN** Zarzyckiego, Żaka
i Czerniaka. Nazwa „vOFN” w tym repozytorium oznacza wyłącznie klasyczny vOFN
z artykułu; wszystko, co liczy vofnq, to qOFN. W kodzie: klasa `QOFN`
(`StepVOFN` pozostaje jako alias zgodności).

Dokument ma trzy części: historia zmian od OFN do qOFN, podstawy matematyczne
(z formalnym porównaniem vOFN i qOFN w §2.8) i znaczenie dla rozwiązania.

---

## 1. Historia: od OFN przez vOFN do qOFN

| Etap | Kto, kiedy | Reprezentacja liczby | Co wniósł | Co zostało otwarte |
| --- | --- | --- | --- | --- |
| **OFN** | W. Kosiński, P. Prokopowicz, D. Ślęzak, ok. 2002–2003 | para funkcji `(f, g)` na [0, 1]: zbocze rosnące i opadające | uporządkowanie (kierunek), arytmetyka punktowa na funkcjach, przestrzeń liniowa: `A − A = 0`, brak narastania rozmycia | liczby „niewłaściwe”, reprezentacja funkcyjna trudna obliczeniowo |
| **vOFN** | H. Zarzycki, A. Żak, J. M. Czerniak, *Applied Sciences* 15(13):7427, 2025 | trapez `A[a, b, c, d]` jako dwa wektory `F_A`, `G_A` | reprezentacja skończona (4 liczby), arytmetyka po współrzędnych, rząd `S_A ∈ {−1, 0, 1}`, operator normalizacji kształtu (SNO), metryka porównań | tylko odcinek na zboczu, tylko liczby rzeczywiste |
| **qOFN (schodkowy)** | Ewald, projekt vofnq, grudzień 2026 | `2K` współrzędnych na wspólnej siatce poziomów `μ_1 … μ_K` | kształt zbocza przez K punktów, współrzędne zespolone, zastosowanie do symulacji kwantowej | błędy niezależne między bramkami (patrz sekcja 3) |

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

### 2.8 Formalna różnica między vOFN a qOFN

**Przestrzenie.** vOFN to wektor `v = (a, b, c, d) ∈ ℝ⁴`, którego zbocza są
odcinkami. qOFN to wektor `q = (F_1, …, F_K, G_K, …, G_1) ∈ 𝔽^{2K}`,
𝔽 ∈ {ℝ, ℂ}, na siatce `μ_k = (k−1)/(K−1)`. Działania w obu są po współrzędnych.

**Rzut i zanurzenie.** Definiujemy dwa odwzorowania:

```latex
\pi : \mathbb{F}^{2K} \to \mathbb{F}^{4}, \qquad \pi(q) = (F_1,\, F_K,\, G_K,\, G_1),
```

```latex
\iota_K : \mathbb{R}^{4} \to \mathbb{R}^{2K}, \qquad
\iota_K(a,b,c,d) = \big(a + (b-a)\mu_k\big)_{k=1}^{K} \,\Vert\, \big(d + (c-d)\mu_k\big)_{k=K}^{1}.
```

1. **π jest homomorfizmem pierścieni** (wybiera współrzędne): dla każdego
   działania ∘ ∈ {+, −, ·, /} zachodzi `π(A ∘ B) = π(A) ∘ π(B)`. Arytmetyka
   vOFN jest więc dokładnie arytmetyką qOFN obciętą do poziomów μ = 0 i μ = 1.
2. **ι_K jest prawą odwrotnością π i odwzorowaniem liniowym:**
   `π ∘ ι_K = id`, `ι_K(A + B) = ι_K(A) + ι_K(B)`, `ι_K(λA) = λ ι_K(A)`.
   Dla K = 2 ι_K jest identycznością — vOFN to qOFN z K = 2.
3. **Dla K > 2 ι_K nie zachowuje mnożenia.** Iloczyn dwóch zboczy liniowych jest
   kwadratowy w μ, a vOFN zastępuje go cięciwą między iloczynami końców.
   Różnica jest jawna:

   ```latex
   \big(\iota_K(A)\cdot\iota_K(B)\big)_{F_k} - \iota_K(A\cdot B)_{F_k}
     = -\,\mu_k(1-\mu_k)\,(b_A-a_A)(b_B-a_B),
   ```

   i analogicznie dla zbocza G z `(c − d)` w miejsce `(b − a)`. Znika tylko na
   końcach (μ = 0, 1) albo gdy któreś zbocze jest pionowe (liczba ostra na
   tym zboczu). Przykład: A = B = [0, 1, 1, 2], K = 3, μ = 0,5: qOFN daje
   0,25, vOFN 0,5.
4. **Wniosek: qOFN zachowuje krzywiznę, vOFN ją linearyzuje.** Iloczyn qOFN
   to dokładne próbki iloczynu OFN (`(f_A f_B)(μ_k)`, §2.2), iloczyn vOFN to
   ich interpolacja liniowa między końcami. To samo dotyczy dzielenia, potęg
   i funkcji nieliniowych (cos, sin w bramkach): vOFN zna je tylko na końcach
   zboczy, qOFN na każdym z K poziomów.
5. **Błąd reprezentacji kształtu.** Jeśli zbocze OFN `f` jest klasy C², to
   jego łamana qOFN spełnia

   ```latex
   \max_{\mu\in[0,1]} \big| f(\mu) - (I_K f)(\mu) \big| \;\le\; \frac{\max|f''|}{8\,(K-1)^2},
   ```

   a dla vOFN (K = 2) ograniczenie wynosi `max|f''| / 8` — nie maleje.
   Zbieżność trójkąta do Monte Carlo przy rosnącym K (E1) jest tego skutkiem.
6. **Kierunek jest zgodny.** `S_qOFN(A) = sign(G_1 − F_1) = sign(d − a) =
   S_vOFN(π(A))`: qOFN dziedziczy orientację vOFN, bo kierunek zależy tylko od
   końców, które zachowuje π.
7. **Ciało współczynników.** vOFN jest nad ℝ; qOFN nad ℂ, co jest potrzebne
   dla amplitud. Wielkości kształtu (nośnik, rdzeń, kierunek, centroid) mają
   sens tylko dla qOFN rzeczywistych.

| | vOFN | qOFN |
| --- | --- | --- |
| Przestrzeń | ℝ⁴ | 𝔽^{2K}, 𝔽 ∈ {ℝ, ℂ} |
| Zbocze | odcinek | łamana przez K punktów |
| Związek | `vOFN = π(qOFN)` | `qOFN ⊇ ι_K(vOFN)` |
| Dodawanie, mnożenie przez skalar | zgodne z ι_K | zgodne z ι_K |
| Mnożenie, dzielenie, funkcje nieliniowe | cięciwa między końcami | dokładne próbki na K poziomach |
| Błąd kształtu zbocza C² | ≤ max\|f''\|/8 | ≤ max\|f''\|/(8(K−1)²) |
| Kierunek | `S_A` | `S(π(A)) = S_A` |

Tożsamości 1–3 i 6 są sprawdzane w `tests/test_vofn_vs_qofn.py`.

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
