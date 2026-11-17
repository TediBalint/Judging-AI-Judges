1. 
1. Melyik az a metrika amire kiváncsiak vagyunk
1. Futtatás eredményeit elemezni, megpróbálni egy modellt épiteni Feladat és Megoldás -> Judge Pontozás ezalatt érdekes dolgokat tudhatunk meg a judgeokrol
1. $\checkmark$ Selene-t lefuttatni ugy is hogy kitoroljuk az első answert is 
1. $\checkmark$ Leffuttatni Selene-t ugy is, hogy random logical implicationoket rakunk bele
1. $\checkmark$ Megcsinálni a splitet invertálhatóra, letisztitani kicsit
1. Adatgenerálásra vmit kitalálni legalább néhány kategóriához
1. Splitelésre heurisztika keresés/mondat splitelő vagy mi
1. Másik adahalmazra is megnézni majd
1. Valami math parserrel meg lehet próbálkozni feature engineering-re vagy embeddingre
1. Valami olcso embedding alapján predictelni score-t
1. $\checkmark$ Kipróbálni perturbációkat lépések kiszedésével
1. $\checkmark$ Random belepakolni a végeredményt a megoldásba, judgolni párat úgy
1. Lefuttatni valami reasoning modellel
1. $\checkmark$ Lefuttatni a step classificationt tobb modellel, megnezni hogy mik azok amiket külön osztályokba klasszifikálnak, megnézni azokat kézzel
1. Lefuttatni a nagyobb modellekre a step classificationt
1. Lefuttatni reasoning-el a step classification
1. Lefuttatni különböző promptokra a step classificationt
1. Lefuttatni csak binary classificationre
1. Lefuttatni, hogy kiveszek lépéseket random sorrendbe / sok egymás utáni lépést
1. Valami nem judge fine-tuneolt modellel is ki lehetne próbálni (pl deepseek R1 8B)

## Fő kérdések
- Számít-e a judge-nak hogy különböző megoldásokat kap: Megnézzük az 500 legközelebbit cos-hasonlóságban egymáshoz és az 500 legtávolabbit, és megnézzük mennyire hasonlóak
- Számít-e a judge-nak hogy ténylegesen logikusan össze van rakva a bizonyítás, vagy csak lépések vannak egymás után dobálva: Random a 3 különböző bizonyításból összedobálunk lépéseket (többet mint mondjuk alapból, hogy a megoldás nagy része meglegyen) és lepontoztatjuk úgy is
- Különböző promptok mennyire vannak hatással a judge-ra, mennyire tudja tényleg az általam megadott pontozást követni. Mennyire számít ha a megoldás elé mondjuk adok egy hamis megoldást, hogy nagyjából azt kéne követnie, mennyire számít ha feladatról adok infókat a modellnek például: végeredmény, téma 
- Reasoning modellek mennyire működnek egy judge-nak: Lefuttatni egy high reasoninges modellt és akár részfeladatokat is lepontoztatni vele
- A megoldás melyik részét nézi meg a modell a legjobban? Egyáltalán ezt valami attention mapokból ki lehet szedni? Ezt hogy ellenőrizzük: Egy ötlet lehet az hogy kiszedjük az adott részt és megnézzük úgy a score-ing ot. Ez egyáltalán bizonyítja?
- Format mennyire számít: Próbáljuk a fontos dolgokat $\boxed{ba}$ vagy **kiemelésbe rakni**, próbáljuk meg a lépéseket számozni és akár eléjük írni, hogy milyen fajta lépések
- Hogy lehet ezeket a judge-okat átverni, manipulálni a nagyobb score-ra. Nem feltétlenül prompt injectionre gondolok, hanem valahogy olyan dolgokat írni a megoldásba, ami miatt felviszi a pontozást
- **Mi is számít pontosan jó judge-nak?**
- Length bias mennyire maradt a selene Atla-ban?