---
theme: default
title: "Segmentacja zwierząt domowych"
colorSchema: light
transition: slide-left
layout: cover
---

# Segmentacja zwierząt domowych

### Metody klasyczne, sieć neuronowa i podejście hybrydowe

Rozpoznawanie wzorców

---

# Plan prezentacji

1. Dane
2. Metody klasyczne (laboratorium A)
3. Gotowa sieć neuronowa (laboratorium B)
4. Podejście hybrydowe (laboratorium B)
5. Podsumowanie

---
layout: section
---

# 1. Dane

---

# Oxford-IIIT Pet

Zdjęcia kotów i psów 37 ras. Do każdego zdjęcia jest ręcznie przygotowana maska segmentacji, tzw. **trimapa**.

Każdy piksel ma jedną z trzech etykiet:

- **zwierzę**
- **tło**: cała reszta
- **obszar niejednoznaczny**: pas wokół konturu (futro, wąsy, rozmyte krawędzie), **pomijany w ocenie**

<br>

Dla wszystkich metod korzystamy z tego samego podziału:

- **zbiór treningowy** do uczenia (gotowa sieć go nie potrzebuje)
- **zbiór walidacyjny** do wyboru metod i ich parametrów
- **zbiór testowy** odłożony na końcowe porównanie

---
layout: two-cols
layoutClass: gap-6
---

# Zdjęcia i maski

Od lewej: zdjęcie, surowa trimapa i binarna maska zwierzęcia, którą chcemy przewidzieć.

Na trimapie:

- fioletowy to **zwierzę**
- morski to **tło**
- żółty to **obszar niejednoznaczny**

Dane są bardzo różnorodne: zwierzęta bez sierści i puszyste, słabe oświetlenie, zagracone tło, zwierzęta ucięte przez kadr.

Warto spojrzeć na wąsy kota bengalskiego: nawet człowiek nie narysuje tu precyzyjnej granicy, dlatego są oznaczone jako niejednoznaczne.

::right::

<img src="/img/data-examples.png" class="h-120 mx-auto" />

---
layout: section
---

# 2. Metody klasyczne

---

# Metody klasyczne

---
layout: section
---

# 3. Gotowa sieć neuronowa

---

# DeepLabV3 + MobileNetV3

Sieć do segmentacji semantycznej z biblioteki torchvision, użyta **tak jak jest, bez uczenia na naszych danych**.

- **DeepLabV3** przypisuje klasę do każdego piksela, patrząc na obraz w kilku skalach
- **MobileNetV3** to lekki szkielet sieci, wystarczająco szybki nawet bez mocnej karty graficznej
- Wytrenowana na zdjęciach ze zbioru **COCO** z etykietami **Pascal VOC**: 20 klas obiektów + tło

<br>

Model już wie, jak wygląda kot i pies, więc dostosowanie go do naszego zadania jest proste:

<div class="text-center text-2xl mt-6">

kot + pies → **zwierzę** &nbsp;&nbsp;&nbsp;&nbsp; cała reszta → **tło**

</div>

---

# Od zdjęcia do maski

<img src="/img/model-steps.png" class="w-full mb-6" />

1. Zdjęcie jest skalowane i normalizowane, tak jak zdjęcia, na których sieć się uczyła
2. Sieć zwraca po jednej mapie ocen dla każdej klasy
3. Mapy skalujemy z powrotem do **oryginalnego rozmiaru zdjęcia**
4. W każdym pikselu wygrywa klasa z najwyższą oceną, a kot lub pies staje się **zwierzęciem**

<div class="text-sm mt-3">

Na masce wzorcowej czarne są też piksele niejednoznaczne (np. obroża). Nie są one brane pod uwagę w ocenie.

</div>

---

# Przykłady dobrych predykcji

<div class="grid grid-cols-[1fr_2.1fr] gap-6 items-center">
<div>

- **Czarny pies**: miękkie futro, a sylwetka i tak jest czysta
- **Kot we wzory**: pręgi nie rozbijają go na kawałki
- **Puszysty pies**: znalezione całe ciało, aż po łapy

Metody klasyczne oparte na kolorze mają z takimi przypadkami duży problem.

</div>
<img src="/img/model-good.png" class="w-full" />
</div>

---

# Przykłady błędów

<img src="/img/model-bad.png" class="h-80 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3">
<div>

**Drobny kształt ginie**: łapy i futro hawańczyka zlewają się w gładką plamę

</div>
<div>

**Fałszywe detekcje**: obok buldoga fragmenty tła zostały oznaczone jako zwierzę

</div>
</div>

---
layout: section
---

# 4. Podejście hybrydowe

---

# Sieć + klasyczny postprocessing

Sieć wyznacza maskę zwierzęcia, a metody klasyczne próbują ją poprawić.

<div class="text-center text-xl my-3">

zdjęcie → **sieć** → maska → **postprocessing** → maska końcowa

</div>

| Metoda | Co robi | Co ma naprawić |
|---|---|---|
| Składowe spójne | usuwa wyspy mniejsze niż połowa największej | fałszywe detekcje w tle |
| Wypełnianie dziur | wypełnia tło zamknięte wewnątrz maski | dziury w ciele zwierzęcia |
| Otwarcie | erozja, potem dylatacja | cienkie wypustki i drobny szum |
| Zamknięcie | dylatacja, potem erozja | wąskie szczeliny i pęknięcia |

Parametry dobraliśmy na **zbiorze walidacyjnym**, porównując IoU i Dice z maską wzorcową.

---

# Składowe spójne: działanie

<img src="/img/how-components.png" class="w-full my-6" />

1. Szukamy osobnych „wysp”, czyli grup pikseli, które się ze sobą stykają
2. Liczymy pole każdej z nich
3. Usuwamy te, które są **mniejsze niż połowa największej** (na czerwono)

---

# Składowe spójne: przykłady

<img src="/img/components.png" class="h-72 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3 text-base">
<div>

✅ **Pomagają:** fragment tła został wzięty za drugie zwierzę. To osobna wyspa, więc po prostu znika.

</div>
<div>

❌ **Szkodzą:** ręka człowieka dzieli psa na dwie części. Mniejsza część zostaje potraktowana jako szum i usunięta.

</div>
</div>

---

# Wypełnianie dziur: działanie

<img src="/img/how-fill-holes.png" class="h-72 mx-auto my-3" />

- Dziura to tło **ze wszystkich stron otoczone maską**. Zostaje wypełniona (na zielono)
- Wcięcie od dołu łączy się z tłem na zewnątrz, więc **nie jest dziurą** i zostaje bez zmian

---

# Wypełnianie dziur: przykłady

<img src="/img/fill-holes.png" class="h-72 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3 text-base">
<div>

✅ **Pomaga:** sieć zostawiła dużą dziurę w środku sfinksa. Wypełnienie jej odzyskuje ciało kota.

</div>
<div>

❌ **Szkodzi:** sieć poprawnie oznaczyła przerwę między przednimi łapami psa jako tło. Wypełnienie niszczy poprawny detal.

</div>
</div>

---

# Otwarcie: działanie

<img src="/img/how-opening.png" class="w-full my-6" />

1. **Erozja** zdejmuje warstwę z brzegu maski. To, co cienkie albo małe, znika całkowicie
2. **Dylatacja** dokłada tę warstwę z powrotem. Duży kształt wraca do swojego rozmiaru
3. Tego, co zniknęło całe, nie ma już z czego odtworzyć: **ogonek i kropki przepadają** (na czerwono)

---

# Otwarcie: przykłady

<img src="/img/opening.png" class="h-72 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3 text-base">
<div>

✅ **Pomaga:** fałszywa plamka w rogu znika. Nie wszystkie, większa na górze przetrwała.

</div>
<div>

❌ **Szkodzi:** sfinks ma bardzo cienkie łapy. Otwarcie nie odróżnia cienkiej łapy od szumu i ją ucina.

</div>
</div>

---

# Zamknięcie: działanie

<img src="/img/how-closing.png" class="w-full my-6" />

1. **Dylatacja** rozszerza maskę, aż brzegi wąskiej szczeliny się ze sobą zleją
2. **Erozja** zwęża maskę z powrotem do pierwotnego rozmiaru
3. Zlanej szczeliny nic już nie otwiera: **zostaje zasklepiona** (na zielono)

---

# Zamknięcie: przykłady

<img src="/img/closing.png" class="h-72 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3 text-base">
<div>

➖ **Trochę pomaga:** część drobnych dziurek w masce nakrapianego psa zostaje zasklepiona.

</div>
<div>

➖ **Trochę szkodzi:** wypełnia dziurki wewnątrz fałszywej detekcji, więc ta robi się odrobinę większa.

</div>
</div>

---
layout: section
---

# 5. Podsumowanie

---

# Porównanie metod postprocessingu

| Metoda | Dobra na | Zła na | Ogólnie |
|---|---|---|---|
| **Składowe spójne** | osobne fałszywe detekcje | zwierzę przecięte przez przeszkodę, kilka zwierząt | **zdecydowanie najbardziej przydatne** |
| **Wypełnianie dziur** | dziury w ciele | prawdziwe przerwy, np. między łapami | prawie neutralne |
| **Otwarcie** | drobny szum | cienkie łapy, ogony, uszy | lekka poprawa |
| **Zamknięcie** | drobne szczeliny | dziurki w fałszywych detekcjach | praktycznie bez efektu |
| **Wszystkie razem** | łączy zalety | dziedziczy wady | **na poziomie samych składowych spójnych** |

---

# Wnioski

- **Lekka, gotowa sieć rozwiązuje większość problemu**, bez żadnego uczenia na naszym zbiorze
- Jej typowe błędy to **zgubione detale** i **sporadyczne fałszywe detekcje**
- Postprocessing daje **średnio niewielką poprawę**, ale na pojedynczych zdjęciach potrafi **mocno pomóc albo mocno zaszkodzić**
- Największą poprawę daje **usuwanie małych składowych spójnych**

<br>

**Dalej:** uruchomienie wybranych wariantów na zbiorze testowym i porównanie ich z metodami klasycznymi.

<div class="text-xs opacity-60 mt-4">Wszystkie dotychczasowe obserwacje pochodzą ze zbioru walidacyjnego.</div>
