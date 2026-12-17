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
5. Fine-tuning (laboratorium B)
6. Podsumowanie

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

# Metoda podstawowa: GrabCut

<div class="grid grid-cols-[1fr_1.5fr] gap-6 items-center">
<div>

GrabCut opisuje kolory zwierzęcia i kolory tła, a potem tnie obraz tam, gdzie **sąsiednie piksele się różnią**.

Musi od czegoś zacząć. Nie znamy położenia zwierzęcia, więc zakładamy:

- **brzeg zdjęcia** (5%) to na pewno tło
- **reszta** to być może zwierzę

Taki start nic nie mówi o tym, gdzie jest zwierzę. U kota na dole do maski trafiła **kanapa**.

</div>
<img src="/img/classical-basic.png" class="w-full" />
</div>

---

# Metoda ulepszona: lepszy start

<img src="/img/classical-steps.png" class="w-full my-4" />

1. Zmniejszamy zdjęcie do 320 px
2. Dzielimy je na ok. 300 **superpikseli**, czyli małych obszarów o podobnym kolorze
3. Klasyfikator (drzewa decyzyjne) ocenia, **czy dany superpiksel to zwierzę**
4. Pewne miejsca są ustalone (białe i czarne), o **szarych decyduje GrabCut**
5. Usuwamy małe składowe, wypełniamy dziury i wracamy do oryginalnego rozmiaru

<div class="text-sm mt-3">

Klasyfikator uczy się na zbiorze treningowym. Przy predykcji nie używamy masek wzorcowych ani sieci neuronowych.

</div>

---

# Co wie klasyfikator?

Superpiksel opisuje 39 liczb. **AUC**: jak dobrze odróżniają zwierzę od tła (0,5 zgadywanie, 1 ideał).

| Grupa cech | Co opisuje | AUC tylko z tej grupy |
|---|---|---|
| **Kontrast** | różnica koloru względem brzegu, środka i sąsiadów | **0,89** |
| **Położenie** | miejsce w kadrze, odległość od środka | 0,84 |
| **Kolor** | średnia i rozrzut w przestrzeni Lab | 0,79 |
| **Tekstura** | wzorce LBP i siła krawędzi | 0,79 |
| **Kontekst** | kolory i proporcje całego zdjęcia | 0,57 |
| **Wszystkie razem** | 39 cech | **0,96** |

<div class="text-sm mt-2">

Wszystkie grupy razem są lepsze niż każda osobno. AUC na zbiorze walidacyjnym, uczenie na 1500 zdjęciach.

</div>

---

# Wyniki na zbiorze testowym

Średnia po 3669 zdjęciach. Parametry wybrane wcześniej na zbiorze walidacyjnym.

| Metoda | IoU | Dice |
|---|---|---|
| Podstawowa: GrabCut od prostokąta | 0,679 | 0,766 |
| Sam klasyfikator | 0,777 | 0,858 |
| Klasyfikator + GrabCut | 0,820 | 0,881 |
| **Ulepszona: klasyfikator + GrabCut + czyszczenie** | **0,823** | **0,883** |

<div class="mt-4">

- Najwięcej daje **dobry punkt startowy**, czyszczenie maski zmienia niewiele
- Metoda ulepszona wygrywa na **75% zdjęć**, ale nie na wszystkich
- Zdjęć z IoU poniżej 0,5 jest **10% zamiast 24%**

</div>

---

# Metoda podstawowa i ulepszona: przykłady

<div class="grid grid-cols-[1fr_2fr] gap-6 items-center">
<div>

- **Kot bengalski**: kanapa znika z maski
- **Spaniel**: obie metody radzą sobie dobrze, zostaje kawałek tła nad grzbietem
- **Samojed**: pies wypełnia kadr, więc brzeg zdjęcia **nie jest tłem**. Lepszy start pomaga, ale tylko częściowo

<div class="text-sm mt-4">

<span style="color:#dc322f">■</span> tło wzięte za zwierzę<br>
<span style="color:#268bd2">■</span> pominięty fragment zwierzęcia

</div>

</div>
<img src="/img/classical-examples.png" class="w-full" />
</div>

---

# Błędy: za duża maska

<img src="/img/classical-over.png" class="h-80 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3 text-base">
<div>

**Samojed:** klasyfikator uznał kawałek ziemi za pewne zwierzę. GrabCut **nie może tego cofnąć**, a do tego uczy się koloru ziemi.

</div>
<div>

**Chin japoński:** człowiek też jest w środku i odcina się od tła. Metoda **nie wie, jak wygląda pies**.

</div>
</div>

---

# Błędy: za mała maska

<img src="/img/classical-under.png" class="h-80 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3 text-base">
<div>

**Beagle:** głowa jest znaleziona, ale biało-czarny tułów ma **inne kolory** i trafia do tła.

</div>
<div>

**Basset:** czarne uszy na czarnym tle. Nie ma **ani różnicy koloru, ani krawędzi**, wzdłuż której można ciąć.

</div>
</div>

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

# 5. Fine-tuning

---

# Douczanie sieci na naszych danych

Sieć już dużo umie, więc **nie uczymy jej od zera**. Wymieniamy ostatnią warstwę (21 klas → 2 klasy) i krótko uczymy całość dalej.

<img src="/img/finetuning-curves.png" class="h-52 mx-auto my-2" />

- **2944 zdjęcia** treningowe, 8 epok, losowe skalowanie, kadrowanie, odbicia i zmiany kolorów
- Nowa warstwa uczy się **10 razy szybciej** niż wcześniej wyuczony szkielet
- Piksele niejednoznaczne są **pomijane w funkcji straty**
- Zapisujemy epokę z najlepszym IoU na zbiorze walidacyjnym (siódmą)

---

# Fine-tuning: przykłady

<img src="/img/finetuning-examples.png" class="h-80 mx-auto" />

<div class="grid grid-cols-2 gap-6 mt-3 text-base">
<div>

✅ **Pomaga:** gotowa sieć w ogóle nie zauważyła sfinksa. Po douczeniu maska jest prawie idealna.

</div>
<div>

❌ **Szkodzi:** fragment człowieka zostaje uznany za zwierzę. Gotowa sieć nie popełniała tu tego błędu.

</div>
</div>

---
layout: section
---

# 6. Podsumowanie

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

# Porównanie końcowe na zbiorze testowym

| Metoda | IoU | Dice | Zdjęcia z IoU < 0,5 |
|---|---|---|---|
| Klasyczna podstawowa | 0,679 | 0,766 | 23,6% |
| Klasyczna ulepszona | 0,823 | 0,883 | 10,1% |
| Gotowa sieć | 0,950 | 0,969 | 1,7% |
| Gotowa sieć + postprocessing | 0,953 | 0,970 | 1,8% |
| Sieć po fine-tuningu | 0,966 | 0,980 | 0,5% |
| **Sieć po fine-tuningu + postprocessing** | **0,968** | **0,981** | **0,5%** |

<div class="mt-4">

- **Fine-tuning** daje najlepszy wynik i trzy razy rzadziej zawodzi całkowicie
- **Postprocessing** poprawia średnią tylko o 0,001-0,003

</div>

---

# Wnioski

- **Metody klasyczne** zależą od dobrego punktu startowego. Porównują kolory i tekstury, ale **nie wiedzą, czym jest zwierzę**
- **Lekka, gotowa sieć rozwiązuje większość problemu**, ale czasem całkiem pomija zwierzę, np. sfinksa
- **Postprocessing** daje średnio niewielką poprawę, ale na pojedynczych zdjęciach potrafi **mocno pomóc albo mocno zaszkodzić**
- **Fine-tuning** daje najlepsze maski, ale wymaga masek wzorcowych i karty graficznej, a czasem **myli ludzi ze zwierzętami**

<br>

<div class="text-xs opacity-60 mt-4">Wyniki w tabeli końcowej pochodzą ze zbioru testowego, parametry wybrano na zbiorze walidacyjnym.</div>
