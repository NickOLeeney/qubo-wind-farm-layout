# 1. Calcolo del gradiente dell'AEP sul layout base
- Prendo il layout base. Al primo round è la baseline del paper.
- Calcolo il gradiente per differenze finite centrali. Prendo la turbina *i* e la sposto in 4 posizioni, tenendo ferme le altre 80: (xᵢ + h, yᵢ), (xᵢ − h, yᵢ), (xᵢ, yᵢ + h), (xᵢ, yᵢ − h).
- Per ognuna valuto l'AEP globale di tutto il layout. In totale 4 × 81 = 324 valutazioni AEP.
- Calcolo il gradiente per la turbina *i*, ottengo un vettore grad_i = (∂AEP/∂xᵢ, ∂AEP/∂yᵢ) = ((AEP(xᵢ+h) − AEP(xᵢ−h)) / 2h, (AEP(yᵢ+h) − AEP(yᵢ−h)) / 2h,), e lo stesso per y. Ottengo un vettore in GWh per metro. Lo uso in due modi:
    a) il segno delle due componenti dice in che verso muovere la turbina lungo x e lungo y (§ 3.1);
    b) l'intensità serve a calcolare il guadagno previsto, cioè ρ = grad_i*s (§ 4).

*h* è lo spostamento di prova delle differenze finite, h = 0.5 m è fisso, non tarato. Va scelto:
    a) molto più piccolo della scala su cui cambia una scia (decine o centinaia di metri, D = 198 m), così la derivata è accurata. 
    b) abbastanza grande da non risentire degli arrotondamenti numerici: l'AEP vale circa 2.9 milioni di MWh, ben dentro la precisione del double.


# 2. Costruzione della codifica e dell'ambiente del round

A ogni round si ricostruiscono:

a) **Tabella delle mosse** con il passo *s* corrente. È la "traduzione" che il round usa per passare
dai bit agli spostamenti. Per ogni turbina elenca i 4 spostamenti possibili, uno per ogni
combinazione dei suoi 2 bit. Si costruisce una volta all'inizio del round.

Per la turbina *i*, sia *s* il passo del round e siano *sign_x* e *sign_y* i segni delle componenti
x e y del gradiente della turbina *i*, cioè di ∂AEP/∂xᵢ e ∂AEP/∂yᵢ.
Le sue 4 mosse sono:

    table[i, 0] = (0, 0)                          # m = 0: ferma
    table[i, 1] = (s * sign_x, 0)                 # m = 1: passo lungo x
    table[i, 2] = (0, s * sign_y)                 # m = 2: passo lungo y
    table[i, 3] = (s * sign_x, s * sign_y)        # m = 3: diagonale a 45°

Lo stesso vale per le altre 80 turbine, ognuna con i propri segni: in tutto 81 × 4 = 324 mosse,
cioè un array di forma (81, 4, 2), dove l'ultimo indice è (Δx, Δy) in metri. Del gradiente entra
solo il segno, non l'intensità.

I 2 qubit della turbina scelgono la riga: m = bit_x + 2·bit_y (00 → ferma, 10 → x, 01 → y,
11 → diagonale). Il layout candidato è base + mossa scelta da ciascuna turbina.

b) **Catena dei qubit** (`spatial_chain_order`). Le 81 turbine vengono messe in un ordine 1D in cui
turbine vicine nello spazio sono vicine sulla catena. La turbina in posizione *k* sulla catena
occupa i qubit 2k (bit x) e 2k+1 (bit y). Serve all'MPS: i CNOT fra qubit vicini sulla catena
costano poco (χ piccolo).

b2) **Solo per l'N-local con la scia** (`wake_entangler_layers`):
- per ogni coppia di turbine (*i*, *j*) **entro 2.5 km** calcolo la perdita per scia
  L_ij = 2·AEP(*i* da sola) − AEP(*i* e *j* insieme), con layout di 2 turbine e il modello
  ufficiale;
- per ogni turbina *i* scelgo i **2 partner con L_ij più alta** fra quelli entro 4
  posizioni sulla catena (per tenere χ piccolo). Una turbina può finire con più di 2 legami,
  perché può essere scelta come partner da altre (sul baseline da 2 a 5, 101 legami in tutto);
- i legami si dividono in **gruppi** senza turbine in comune (un qubit può stare in un solo CNOT
  per layer);
- nell'ansatz:
  - **layer pari**: CNOT fra il bit x e il bit y della stessa turbina, per tutte le turbine;
  - **layer dispari**: CNOT fra le turbine in scia, un gruppo sui bit x (x di *i* con x di *j*) e
    un gruppo sui bit y. Ogni gruppo si usa una sola volta: con 6 layer ci sono 6 posti, e sul
    baseline bastano per tutti i 5 gruppi;
- queste AEP di coppia sono contate a parte, non nel budget delle 400k valutazioni.

c) **Objective** (`LayoutObjective`): bitstring → layout (base + mosse) → repair → AEP.
Preparo la pipeline di valutazione del layout:
- Il repair fa tre cose: riporta nel dominio le turbine uscite, allontana le coppie a meno di
  396 m, e se resta una violazione riporta le turbine coinvolte alla posizione base. Il layout
  valutato è quindi sempre feasible.
- Ogni AEP calcolata conta nel budget. C'è una cache: i bitstring già visti nel round non
  costano di nuovo.


# 3. Applico il VQA

## 3.1 Encoding quantistico
- Per ogni turbina definisco 2 qubit, "sposta di *s* lungo x" e "sposta di *s* lungo y", nel verso
  in cui il gradiente dice che l'AEP cresce: 81 × 2 = **162 qubit**.
- I qubit non scelgono "quanta" componente del gradiente prendere: scelgono se fare un passo di
  **lunghezza fissa *s*** lungo ciascun asse. Indicando la coppia come (bit x, bit y):

| bit (x, y) | Mossa | Lunghezza |
|---|---|---|
| 0 0 | nessuno spostamento | 0 |
| 1 0 | (*s*·segno(∂x), 0): passo *s* lungo x | *s* |
| 0 1 | (0, *s*·segno(∂y)): passo *s* lungo y | *s* |
| 1 1 | (*s*·segno(∂x), *s*·segno(∂y)): diagonale a 45° nel quadrante del gradiente | *s*·√2 |

- Del gradiente si usa **solo il segno** delle componenti, non il modulo. Le mosse quindi non seguono
  la direzione effettiva del gradiente: la diagonale è sempre a 45° e coincide con il gradiente solo
  se |∂x| = |∂y|. Il modulo serve solo a fine round, per il guadagno previsto e ρ (§ 4).

## 3.2 Inizializzazione (all'inizio di ogni round)
- **Stato dei qubit:** ogni esecuzione del circuito parte da |0…0⟩. È lo stato di ingresso di
  qualunque circuito, non solo del primo. Se il circuito lo lasciasse invariato, il layout sarebbe
  quello base.
- **Passo *s*:** 4 m solo al primo round del run. Poi lo decide la regola di § 4. Nei tentativi
  dopo una rilocazione riparte da 16 m.
- **Parametri θ:** non sono casuali. È un **warm start** deterministico:
  - tutti i θ valgono 0, tranne l'ultimo layer di RY, posto a θ₀ = 2·arcsin(√p₀) ≈ 0.348 rad
    (≈ 19.9°), con p₀ = 0.03;
  - con i θ dei layer precedenti a zero lo stato resta |0…0⟩, e i CNOT (con il controllo a 0) non
    fanno nulla, con qualunque topologia (brickwork, scia, nessuna);
  - l'ultimo layer mette ogni qubit in cos(θ₀/2)|0⟩ + sin(θ₀/2)|1⟩, quindi ogni bit vale 1 con
    probabilità 3 %, indipendentemente dagli altri;
  - all'inizio il circuito propone layout vicini alla base: in media ~4.9 bit accesi su 162, cioè
    ~4.8 turbine spostate, le altre ferme;
  - a ogni round i θ **ripartono dal warm start**: i parametri del round precedente non vengono
    riusati.

## 3.3 Forward: campionamento dei bitstring
- A ogni iterazione SPSA (§ 3.5) si eseguono **due** circuiti, θ + c_k·Δ e θ − c_k·Δ, con **64 shot
  ciascuno**: 128 bitstring per iterazione. I due circuiti usano gli stessi numeri casuali per
  campionare, così la differenza fra i loro risultati dipende solo dai parametri e non dal caso.
- Il circuito è simulato come **MPS** (quimb), in modo esatto: χ = 8 con il brickwork, χ ≈ 30 con
  la scia.
- I bitstring si campionano un qubit alla volta, in modo esatto: il primo bit dalla sua probabilità,
  il secondo condizionato al primo, e così via.
- Ogni bitstring viene convertito in un layout (base + mosse) e poi passa per il **repair**:
  - le turbine fuori dominio vengono riportate dentro;
  - quelle a meno di 396 m vengono allontanate;
  - se resta una violazione, le turbine coinvolte tornano alla posizione base.

  Infine si calcola l'**AEP** del layout riparato. I bitstring già visti nel round vengono presi
  dalla cache e non costano. Ottengo così fino a 128 layout candidati, tutti feasible.
- Il **miglior layout mai campionato** nel round viene sempre conservato, da qualunque iterazione
  o circuito provenga: alla fine del round è il candidato a nuova base (§ 5).

## 3.4 Loss: CVaR
- Per **ciascuno dei due circuiti**: degli AEP dei suoi 64 shot prendo il 25 % migliore (16 shot) e
  ne faccio la media. Un bitstring uscito più volte conta più volte, quindi è equivalente a una media
  ponderata per le occorrenze. È la **CVaR** con α = 0.25.
- La loss per SPSA è −CVaR. A ogni iterazione ho quindi due valori: loss(θ + c_k·Δ) e
  loss(θ − c_k·Δ).
- La CVaR serve solo a guidare SPSA. Non è il "guadagno reale" di ρ (§ 4), che invece si calcola
  sul miglior layout del round.

## 3.5 Ottimizzatore: SPSA
- A ogni iterazione si estrae un **nuovo** Δ: un vettore di ±1 casuali, uno per parametro (1134
  parametri con RY, 2268 con RY + RZ).
- **Stima del gradiente:** ĝ = (loss(θ + c_k·Δ) − loss(θ − c_k·Δ)) / (2·c_k) · Δ. Bastano 2
  valutazioni della loss, qualunque sia il numero di parametri.
- **Aggiornamento:** θ ← θ − a_k·ĝ.
- **Passi** (regola standard di Spall), con k = numero dell'iterazione:
  - perturbazione: c_k = c / (k+1)^0.101, con c = 0.15 rad;
  - passo: a_k = a / (k+1+A)^0.602, con A pari al 10 % delle iterazioni previste nel round.
- **Calibrazione di a:** a inizio round si fanno 4 iterazioni di prova (le loro valutazioni contano
  nel budget e i loro campioni nella ricerca del migliore), e si sceglie a in modo che il primo passo
  muova ogni parametro di circa 0.3 rad.

## 3.6 Ciclo interno
Ripeto § 3.3 → 3.4 → 3.5 finché vale una delle due condizioni:
- il round ha usato **6000 valutazioni AEP**, oppure
- da **1500 valutazioni** il miglior layout del round non migliora (pazienza).

Ogni iterazione costa fino a 128 valutazioni (meno con la cache), quindi un round fa circa
**15–50 iterazioni** SPSA. Alla fine del round i θ finali vengono scartati: conta solo il miglior
layout campionato, che passa a § 4 (passo) e § 5 (re-centering).

Il **ciclo esterno** sono i round (§ 1–5), ripetuti finché c'è budget. Sopra di loro ci sono le
rilocazioni (§ 6). Si parte dal miglior layout ottenuto in § 3.3 → 3.4 → 3.5 e si re-inizializzano i theta con quelli del warmstart


## 3.6 Ciclo esterno - aggiornamento paremtri
Round = § 3.3 → 3.4 → 3.5 fino al raggiungimento di una delle due condizioni sopra citate.

### Aggiornamento del passo s
Guadagno reale = AEP(miglior layout del round) − AEP(base).
Guadagno previsto = ∇AEP · Δs = = Σᵢ₌₁⁸¹ ( ∂AEP/∂sᵢ · dsᵢ), cioè il gradiente moltiplicato per lo spostamento effettivo del miglior layout dopo il repair. È quanto avrebbe dovuto guadagnare se l'AEP fosse lineare.
- ρ = guadagno reale / guadagno previsto:
- ρ ≥ 0.75: la previsione era affidabile, il passo cresce ×1.5 (fino a 32 m), s = 1.5*s;
- ρ < 0.25, oppure nessun guadagno: la previsione non regge, il passo si dimezza, s = 0.5*s;
- in mezzo: il passo resta uguale, s = s;

### Aggiornamento del layout
Se il miglior layout del round migliora la base, diventa la nuova base. Altrimenti la base resta quella di prima, e il passo si è dimezzato. Si torna al punto 1: nuovo gradiente, nuova codifica, θ di nuovo al warm start.



Al nuovo round:
- θ	ripartono dal warm start (nessun riuso)
- gradiente, tabella delle mosse, catena, grafo della scia	ricalcolati sul nuovo miglior layout ottenuto
- cache dei bitstring svuotata (i bitstring hanno un significato nuovo)
- passo s non reinizializzato: aggiornato con ρ (×1.5, ×0.5 o invariato)
- contatore del budget continua: le valutazioni si sommano su tutto il run

6. Rilocazioni fra regioni (livello più esterno)
Per le prime 50k valutazioni si fanno solo round di trust region (§ 1–5).

Poi si alternano:
- Proposta (~10k valutazioni): per ogni regione si stima quanto si perde togliendo ogni turbina e quanto si guadagna aggiungendone una in ogni punto libero (griglia di 50 m più punti sul bordo, a ≥ 396 m da tutte). Per le coppie più promettenti si calcola l'AEP esatta dello spostamento.
Tentativo: si applica la migliore rilocazione e si ri-ottimizza con round di trust region (§ 1–5) per 40k valutazioni, con passo iniziale 16 m.
Accettazione: se il risultato batte il layout migliore finora lo si tiene e si fa una nuova proposta. Altrimenti si prova la prossima coppia di regioni. Dopo 3 tentativi falliti di fila ci si ferma.
Il budget avanzato va a una trust region finale sul layout migliore.

Poi si attua la seguente pipeline di ricollocamento

1. Punti liberi
Sul dominio c'è una griglia fissa di punti ogni 50 m, più punti sul bordo di ogni regione ogni 25 m. Il bordo conta perché lì una turbina è spesso fuori dalle scie. In tutto sono circa 17 000 punti dentro il dominio.
Per il layout corrente si tengono solo i punti liberi, cioè a ≥ 396 m da tutte le 81 turbine, compresa quella che verrà spostata. Così il layout dopo la rilocazione è sempre feasible, senza repair.

2. Perdita di rimozione, per ogni turbina calcolo

rᵢ = AEP(layout, 81 turbine) − AEP(layout senza la turbina i, 80 turbine)


3. Guadagno di inserimento, per ogni punto libero calcolo

gₚ = AEP(layout + una turbina in p) − AEP(layout)
È una valutazione per punto libero, su layout da 82 turbine: alcune migliaia. gₚ conta sia la produzione della nuova turbina sia la scia che proietta sulle altre.

4. Stima della rilocazione

Spostare la turbina i nel punto p vale circa:
ΔAEP(i → p) ≈ gₚ − rᵢ
La stima ignora solo l'interazione fra la vecchia posizione di i e il punto p. Se p è in un'altra regione, quindi lontano, è trascurabile; nei test la stima coincide quasi sempre con il valore esatto.

5. Selezione e calcolo esatto
Per ogni regione si scelgono le 4 turbine con rᵢ più bassa (le più economiche da togliere) e i 40 punti liberi con gₚ più alto. In tutto 20 turbine e 200 punti.
Si formano tutte le coppie (turbina, punto) con regioni diverse, circa 3200, e per ognuna si calcola l'AEP esatta del layout con la turbina spostata.
Per ogni coppia ordinata di regioni (da → a) si tiene la rilocazione migliore: fino a 5 × 4 = 20 proposte, ordinate per ΔAEP esatta.

Costo totale di una proposta: 81 + numero di punti liberi + ~3200 ≈ 10k valutazioni, contate nel budget.

6. Prova delle proposte
Si applica la proposta migliore.
Si ri-ottimizza con round di trust region (§ 1–5) per 40k valutazioni, con passo iniziale 16 m.
Se il risultato batte il layout migliore finora, lo si accetta: diventa il nuovo layout e si fa una nuova proposta da lì.
Se no, si torna al layout di prima e si prova la proposta successiva, cioè un'altra coppia di regioni.
Dopo 3 tentativi falliti di fila ci si ferma, e il budget rimasto va a una trust region finale.

