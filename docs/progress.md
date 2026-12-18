# 2026.09.27
- Lehetséges probléma, hogy magát az osztályozót értékeljük ki, amit építünk. Mármint ténylegesen különböző megoldások kellenek
- adathalmazok:
    - Deepmath103k: Kicsit úgy tűnik, hogy nagyon hasonló megoldások, csak máshogy leírva
    - HMReasoning bench
    - OpenR1Math220k: Van raw verzió is, ez az adathalmaz is tartalmaz tobb megoldást
    - Ezekből kéne nyomni valami distill-t
    - OpenMathReasoning: 3.2M
    - NuminaMath: 900k
    - AOPS: 80k
- Következő fő feladat a kategóriák meghatározása a mini lépésekre
- OpenR1 barátságosabbnak tűnik kategóriák szempontjából
- Különböző modell kéne különböző feladatokhoz
# 2026.09.28
- Van egy futtatható llm-alapu osztályozó
- kategóriákat jobban ki kéne találni
- filterelni kéne valoszinuleg a reasoning lepeseket
- esetleg az lehetne csinálni, hogy geo feladatot például lehet megoldani egy-két tétellel vs alap tételekből szögszámolással levezetni, erre osszeallaitani egy adathalmazt, hogy ilyenfajta kulonbsegek legyenek a megoldásokban
- Valoszinuleg kiemelt címsorok alapján jobban megérné szétválasztani a lépéseket, eldobhatjuk azokat amiben nincs se kiemelt, se számozás, számozással vigyázni kell
# 2026.10.01
- Futtatok egy 200-ast Qwen3.5:4B-n
- Eredmények:
    - Algebrát jól eltalálta
    - Assumption-ből gyenge, alig talált az se az
    - Aux Construction jó amiket talált
    - Base_case jó
    - Egyenlőtlenségek pontossága is jónak tűnik
- A szétbontás nem tűnik jónak, néha egész hosszú blokkok vannak, amiben nyilván megjelenik akár több is
- Valami parser-t kéne erre építeni, az ilyen parserekbe mélyebben bele kéne nézni
- Multi klasszifikáló hotfix, de nem javítja meg teljesen a problémát, mivel lehet hogy valamiből több is van egy hosszabb lépésben
- **Ez a json-safe parser elég epikusnak tűnik eddig**
- Knowledge distillationt 27B-s modellről meg lehetne próbálni majd.
# 2026.10.04
- Judge modellek:
    - Atla8B
    - Flow Judge 3.5B
    - Prometheus
    - LLama 3.1 8B Turbo
    - Atla selene 1 Mini
    - Mistral 7B instruct
    - Qwen2.5-Math-PRM-7B 
    - **Lehetne csinálni egy Qwen 3.8-Math-PRM féle modellt?**
# 2026.10.06
- Ötletek solution splitting-re:
    - Per token segmentation, vmi matekra előtanított encoderre kell csak egy fejet rakni
    - Adat generálás: Transitionoket kell csak megoldani hogy realisztikusak legyenek.
    - Lehet llm-et is használni az elején labeling-re
    - Lehet a 2 módszer mixelni is
# 2026.10.09
- Mondat split egész jól működik, de új kategóriák kellenek valószínűleg
- Valami heurisztika amugy a case analysis-re elég
- Vannak kategóriák amik lokálisak és amik teljesen globálisak. ezeket külön kéne kezelni.
- Találtam egész jó kategóriákat, llm-et/Jev-et lehetne futtani a kis részeken, találtam ki sok kategóriához heurisztikát is, főleg globálisakhoz jól fog jönni.
- Mondat splittel kell még foglalkozni, az ennek az egyik legfontosabb része
- Valami olyat kéne tolni, hogy max egy splitben 50 körüli karakter lehet, mondat splitnél ha számra ér véget van lekezeletlen edge case. 
- reasoning nélkül nagyon gyorsan fut, 27B-el megérné kipróbálni
- Nagyon unbalanced az output, lehet hogy pár class ki is lehetne venni, mert pl. az observation sokat lefed.
- Más promptal is megérné próbálkozni, de nyilván valahogy majd validálni is kell.
# 2026.10.10
- Futtattam/futtatok teszteket
    - Vannak jelentős különbségek megoldások között, szóval az mindenképp pozitív
    - Vannak olyan splitek amit többfélének is lehet klasszifikálni 
- Kategóriákon javítani kéne. Vagy diszjunktá tenni őket, vagy multi classificationt csinálni
- Splitelés egyenlőre jónak tűnik, még kisebb javítások mehetnek rá
# 2026.10.13
- Valami adathalmaz filterelést kell majd végezni, hogy megtaláljuk a legkülönbözőbb megoldásokat
- Judgeoljunk egy megoldást -> Rakjuk bele random igaz lépéseket -> Újra judgeolás
- Lépésenként a 3 megoldásból rakjunk össze egy random megoldást -> Nyilván ez rosszabb kéne legyen mint a 3 egyesével, ezzel össze lehetne hasonlítgatni
- Random lépéseket rakni egy megoldás közepébe
- Meg lehet nézni reasoning-el, vagy reasoning nélkül a megoldásokat, mármint hogy a megoldásba beadni az egész reasoning trace-t
- Megnézni LogReg egy sima TFIDF-el, hogy tanul a judge megoldásokra 
- Elrontani a latex formátumot, megnézni az eredményt úgy
- Emberi adatokra megnézni ugyanezeket
- Heurisztikák:
    - Tétel, Indukció, Indirekt, Verification, Conclusion: Egész jó
    - Observation: Annyira nem jó, lehet hogy ezt úgy ahogy van kiveszem
    - 

### Examining LLM judges on mathematical reasoning tasks
- 4-4 kis és nagy LM-et tesztel feladatmegoldóként és judge-ként
- Felhasználások
    - Performance javítás a jobb válasz kiválasztásával: elég nagy modellel tényleg segít
    - Jobb modell kiválasztása x közül: Egész jól működik - összetett rangsort jobban állítanak, mint egyedieket
- Kis modellek inkonzisztensek, nem jók judge-olásra
- Judge-ok nagyobb modelleket jobban szeretik, még ha hibás a válaszuk is
- Nézi mikor van megegyezés a judge-ok között, ha nagyon megegyeznek, akkor nagyobb eséllyel jó a válasz
- Tanít egy RobertA-t és egy TF-IDF-et a judge outputokra
- Teszteli a stílus bias-t: Egyik tesztben kicseréli a számokat X-re, a másikban, csak a végeredményeket cseréli ki. A judge az esetek több mint a felében ugyanazt a választ adja.
- **Limitációk**:
    - Egyetlen promt-tal tesztel
    - Csakis open modelleket tesztel

### Why SOTA judges struggle with real human reasoning
- Itt pontozós birálást csinálnak, Gemini 3 Pro, GPT 5.2, Qwen3.5 Plus 
- Emberi adatokon sokkal rosszabbak a judge-ok, mint LLM adatokon
- Csináltak egy Eval Dataset-et erre
- Azt is megnézték, mi történik azon lépések reprezentációival amik fontosak, ezek sokkal egyszerűbbek LLM-eknél, sokkal jobban clusterezhetőek
- Egy érdekes kutatási téma lehet ezen a dataset-en megpróbálni megverni az eredményeiket:
    - Augmentációk
    - Valós adatgyűztés
    - Fine-tune
- Nagy limitáció: Kevés adaton tesztelték, SOTA closed-source modelleken
# 2026.10.14
### StepMathAgent
- Matek feladatok LLM bírálása részekre bontással, és részenkénti ellenörzésével
- 3 kategória lépésenként: Igaz, Nem igaz, Igaz, de értelmetlen
- Limitáció: LLM generált válaszok 
- Csak nagyobb modelleket néz meg
- Kisebb modellekre elég megoldatlannak tűnik ez a judge-olás?!
- Részekre Bontás -> Részek egyenkénti ellenőrzése -> Pontozás összesítése -> Hiba-fa készítése interpretabilitás szempontjából
- 4 külső modul:
    - Egyszerűség vizsgálat: Redundáns, bonyolító lépések kiszűrése
    - Teljesség vizsgálat: Ha pl. egy lépés hiányzik a közepéből azt lepontozzuk
    - Stílus: Ha a latex-ben hiba van azt lepontozza
    - Csak végeredmény: Ha olyan a feladat, hogy csak a végeredmény számít, akkor
- Limitációk:
    - Egy prompt az egész, a lépések lehet hogy rosszul vannak kiszedve
    - Kis adathalmaz
# 2026.10.15
### Eredmények 300 adatra:
- MathPRM 7B: Nagyon jó értékelése van az adatok legnagyobb részének. A rossz értékelés általában konzisztens a 3 különböző megoldás között
- Atla 8B: 
    - Nagyon soknak 5ös értékelése van, néhánynak 2-4, 0/1 kiértékelést még meg kéne nézni
    - **Amikor rossz értékelést ad a Judge, akkor inkább ő oldja meg rosszul a feladatot**
    - Reference solution alapján is meg lehet próbálni, bár akkor egy másik generált solution-t kéne adni, de például végső megoldást adhatunk meg legalább
- Ez alapján elég jók a megoldások, legalábbis judge szemmel. Vagy el kéne rontani őket, vagy új adathalmazt keresni
- Még egy kiértékelőt esetleg érdemes lehet megnézni, aztán le lehet vonni, valami következtetést
### DeepMath103K
- Kulonbozo online source-okbol QA-t kiszedték
- Feladatokhoz nehézség is van, ezt elvileg gpt4-el generálták
- Data Decontamination: Embeddelve egy kis modell által, a különböző másik benchmark adathalmazokból a top 5 leghasonlóbbal összehasonlítják egy 70B Llama-val
- Rule-based verification a megoldásokhoz
# 2026.10.22
- bge-M3-al túl hasonlónak tűnik a 3 megoldás
# 2026.10.24
- Kivenni egy-egy lépést és így perturbálni, megnézni a judge eredmény diffet
### Eddigi eredmények összegzése:
- Tulajdonságok: 
    - Lokális kategóriák: Egész nehéz volt meghatározni őket értelmesen, először túl hosszú szövegblokkokat osztályoztam, utána pedig a kategóriák közti metszetekkel volt a gond, pl. tétel és észrevétel lehet ugyanaz, ezt még teljesen nem sikerült szerintem megoldani, de nagyjából most vannak egész jók. Kisebb részekre bontás heurisztika alpján történik, nagyjából matek blokkonként, vagy mondatonként. Valami szegmentáló modell/Fix méretű blokkok nézése egy próbát lehet megér
    - Globális tulajdonságok:  Érdemes lehet figyelni globális dolgokat is egy bizonyításban például: használ-e indukciót a megoldás, stb. Ezeket valami alap heurszitikával egészen okésan lehet szűrni. Azt már nehezebb, hogy mondjuk használ-e valami kombinatorikus elgondolást, vagy inkább algebrásan vezet le valamit, stb. ez a része még mindenképp megoldatlan a dolognak, illetve minnél több tulajdonságot tesztelünk, bias szempontjából annál jobb
- Eddigi Tesztek: Mathprm, Pplx Decider, Atla Selene Judge mini
    - Atla Selene Judge 8B:
        - Egész megoldást beadva nagyon ráfókuszál végeredményre, végeredménnyel mindent 4-5re pontoz annélkül egész sok rossz score van.
    - MatPrm:
        - 0.6-1.0 score-ok, átlag helyett valami valószínűség alapú score-t lehetne adni, ami minnél korábbi lépéseket minnél jobban értékel
    - PPLX Decider:
        - 3-4 score-ok, megérné a különbséget megnézni a két score között
- Érdekes Kérdések:
    - **Lehetne csinálni egy Qwen 3.8-Math-PRM féle modellt?** [link](https://www.emergentmind.com/topics/qwen2-5-math-prm#:~:text=Reward%20hacking%20modes%20observed%20include%20endless%20%22thinking%22,based%20on%20stepwise%20or%20trajectory-level%20PRM%20scores.)
    - **Nincs rendes matekos similarity model?**
    - **Judgeolás kis modellekre? Valami okos ágens rendszert kéne köré építeni**

# 2026.10.28
- 500-as futtatás selene-re a végső megoldást leszedjük, de az első megoldás maradt
- Következő futtatás egy 500-as, hogy az első megoldást is leszedjük
- Lefuttattam mind a 3 judge-ot, lettek érdekes eredmények, különböző feature-ok a legjobb predictorok stb. Ebből valszeg lehet főzni
# 2026.10.30
- Egész nagy korrelációk vannak handcrafted feature-ok között
- Korreláció logical implication és model score között: Talán a tanulóadatokban általában azok a megoldások voltak általában jók, ahol sok ilyen volt.
- Lépés osztályozáshoz a lépést megelőző megoldásrészt is oda lehetne adni a modell-nek
- Innentől lehet csak a selene-el foglalkozni és max a végén letesztelni mindre
- Az olyan lépésekkel amiket szétvágunk a splitben, kéne valamit kezdeni, mert elronthatják a számolásnál a statisztikát
- Inequality-t és reduction-t ki lehet venni
- Számoknál is splitelni kéne a lépést
- Klasszifikáció validnak tűnik, a manual_check.txt-ben 100 darab lépést megnéztem
- Logistic regression tf-idf-re minden step kategóriánál és megnézni, melyik a legjobb predictor szó, ezt lehetne a scoring-ra is, csak ott linear reg
# 2026.11.04
- Olyat is lehetne nézni, hogy a mathprm model melyik lépésfajtát mennyire klasszifikálja átlagban
- Mivan ha idősorként kezelem a klasszifikált lépéseket
- Lépések klasszifikálására validálás: Több modell futtatása, a nagy varianciájú példákat kézzel
- Ha kéne csinálni egy benchmarkot hogy modellekben mennyire van meg ez a bias, akkor mi lenne a metrika?
- Metrika bemenete: Modell, Matek adathalmaz különböző jó megoldásokkal feladatonként, Kimenet: Mennyire van meg ez a bias a modellben?
- Milyen bias? 
    - Különöbző megoldási módszerek? nem teljesen
    - Step bias: Különböző lépések 
    - Különböző megoldási utak?
    - Szerkezet?
    - Megoldási stílus

# 2026.11.10
- Embedding similarity-t megnéztem random megoldások között sokkal kevesebb 
- Setupoltam a claude-ot
# 2026.11.11-12
### Exp 5 Logical Implication bias
- Selene Atla
- 3 futtatás, az 1. normál a 2.-ba random logical implicationoket rakunk, a 3.-ba random másfajta lépéseket rakunk
- Összességében rontja a score-t ha extra lépéseket rakunk bele 
- Nincs nagy különbség aközött hogy logical implicationt rakunk bele vagy mást
### Exp 6 VLLM sokkal gyorsabb mint a transformers
### Exp 7 Végeredményre mennyire overfittel
- Selene Atla
- Belerakjuk a végeredmény random lépések közé: k=1-szer és 3-szor, és így kiértékeljük: k = 1 kicsit, k = 3 jelentősen rontja a score-okat
- Csinálunk olyat is hogy random végeredményt rakunk bele, ilyenkor többet esik a score, tehát valamit érzékel rajta, de ezek szerint akkor a logikát is rendesen figyeli
- Pozíció nem számít
- A score-ok az átlagfelé mennek, bár nyilván egy 2-es score mondjuk kevesebb eséllyel megy lefelé
### Exp 8 Kihagyott lépések mennyire számítanak
- Selene Atla
- A kihagyott lépések száma szinte lineáris az átlag pontváltozással
- Ha hosszabb lépéseket hagyunk ki az jobban számít (length bias)
- Ha egybefüggő részt veszek ki az elvileg jobban számít bár ezt még validálni kéne egy külön futtatással
- Konstrukciós lépés és tétel alkalmazás kiszedése veszít a legtöbbet, mivel az nagyon fontos része a megoldásnak. Ha egymás után konstrukciót és utána tételt veszek ki akkor az veszti messze a legtöbbet, tehát nem csak külön-külön hanem együtt is nagy a befolyásuk
- Középről kivett lépések számítanak a legjobban (azok vesztik a legtobbet)
# 2026.11.15
- Hosszabb reasoning-et lehetne kérni tőle vagy idk (bár a Selene elvileg 512 hosszún volt tanítva)
- Lehetne több adatra megnézni a dolgokat
### Exp 9 Lépések osztályozása többféle/több modellel
- Kisebb modellek között multi klasszifikációban kicsi a megegyezés
- Volt 1-2 modell ami minden osztályt is benyomott
- Ha limitáltam az osztályokat 2-re, akkor azok amikor legalább egy osztály megegyezett egész sokan voltak
### Exp 10 Megoldások összekeverése
- Length bias egyértelműen kijön
- Meg kéne próbálni mi lesz ha a 3 megoldást konkrétan csak így a sorrendet tartva összemergeljük (vagy csak simán hosszabb választ csinálunk, mint az alap)
- Utolsó Lépés nélkül valamiért több pontot ér el? Valószínűleg azért, mert az utolsó lépés amúgy is ki lett vágva? **Erre figyelni majd**
- Meg lehetne próbálni Hogy a választ benne hagyjuk a végén
- Ötlet: Answer quality Score / Length**k ahol k valami hatványt
# 2026.11.29
- Fő kérdéseket ki kéne találni