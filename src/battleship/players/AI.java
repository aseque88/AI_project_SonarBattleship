package battleship.players;

import battleship.belief.BeliefState;
import battleship.belief.Result;
import battleship.belief.StateSampler;
import battleship.engine.Action;
import battleship.engine.Board;
import battleship.engine.Config;
import battleship.engine.GameView;
import battleship.engine.Placement;
import battleship.engine.Ship;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.Random;

/**
 * YOUR AI V2. Whole AI contained in this class (a new AI object is created for each game).
 *
 * ATTAQUE (étape 1) : recherche AND-OR sur les états de croyance.
 *  - Noeud OR  : choix d'une attaque (missile ou sonar sur une case).
 *  - Noeud AND : les percepts possibles d'une attaque, combinés par ESPÉRANCE (les probabilités sont connues ;
 *    le pire cas est presque toujours "raté" et n'apprend rien).
 *  - Entre deux de mes attaques l'adversaire peut déplacer un bateau : chaque fils passe par predict().
 *  - Feuilles : W_SCORE * score - poids_entropie * log2(nombre d'états), +WIN_VALUE si la partie est gagnée.
 *  - Efficacité : feuilles avec extendsBeliefStateFast, approfondissement itératif (profondeur 1, 2, 3) avec
 *    budget de temps, faisceau (seules les meilleures attaques sont développées), présélection des attaques par
 *    cartes de probabilités, percepts rares non développés, table de transposition pour les petits états de
 *    croyance, une seule case par classe de symétrie au premier coup (et coup d'ouverture mémorisé).
 *  - Arbitrage Monte-Carlo entre les attaques que la recherche juge presque équivalentes.
 *
 * DÉFENSE (étape 2) : déplacement silencieux qui minimise le nombre attendu de nouveaux touchés au prochain tir
 * adverse (modélisé avec SON état de croyance, prédit d'un tour) ; placement initial peu central, peu groupé,
 * avec des bateaux mobiles.
 *
 * Chaque bloc s'active/désactive avec une propriété système pour mesurer son effet, par exemple
 *   java -Dai.deep=false -Dai.mc=false -cp bin battleship.Arena AI BasicAI 100
 * (ai.deep, ai.prune, ai.cache, ai.mc, ai.move, ai.place, ai.sonar, ai.depth, ai.budget, ai.debug).
 */
public final class AI {

    // =====================================================================================================
    //  Blocs activables
    // =====================================================================================================

    private static boolean flag(String key, boolean def) {
        String s = System.getProperty(key);
        return s == null ? def : Boolean.parseBoolean(s);
    }

    private static double num(String key, double def) {
        String s = System.getProperty(key);
        return s == null ? def : Double.parseDouble(s);
    }

    private static final boolean B_DEEP = flag("ai.deep", true);    // profondeur 2 et 3 (sinon profondeur 1)
    private static final boolean B_PRUNE = flag("ai.prune", true);  // présélection des attaques (grands états)
    private static final boolean B_CACHE = flag("ai.cache", true);  // table de transposition
    private static final boolean B_MC = flag("ai.mc", true);        // arbitrage Monte-Carlo
    private static final boolean B_MOVE = flag("ai.move", true);    // déplacement silencieux défensif
    private static final boolean B_PLACE = flag("ai.place", true);  // placement initial intelligent
    private static final boolean B_SONAR = flag("ai.sonar", true);  // autoriser mes sonars
    private static final boolean DEBUG = flag("ai.debug", false);   // une ligne par action sur System.err

    // =====================================================================================================
    //  Paramètres
    // =====================================================================================================

    private static final int N = 7;

    // temps (la limite est de 5 s par action)
    private static final long BUDGET_NANOS = (long) (num("ai.budget", 1700) * 1e6);
    private static final long MC_BUDGET_NANOS = (long) (num("ai.mcbudget", 400) * 1e6);

    // profondeur de la recherche et faisceau : BEAM[d] = nombre d'attaques développées à un noeud de profondeur d
    private static final int MAX_DEPTH = (int) Math.min(3, num("ai.depth", 3));
    private static final int[] BEAM = {0, 0, (int) num("ai.beam2", 8), (int) num("ai.beam3", 6)};
    // la profondeur d n'est essayée que si l'état de croyance a moins d'états que cela
    private static final double[] DEPTH_MAX_STATES = {0, 0, num("ai.d2", 3e5), num("ai.d3", 3e4)};

    // grands états de croyance
    private static final double HUGE_STATES = 8e6;   // début de partie : une case par classe de symétrie
    private static final double BIG_STATES = 2e6;    // au-delà : pas de cartes de probabilités
    private static final double PREFILTER_STATES = 3e4; // au-delà : seules les meilleures attaques sont essayées
    private static final int KEEP_FIRE = 12, KEEP_SONAR = 12;
    private static final int CACHE_MAX_STATES = 3000;
    private static final double PREDICT_MAX_STATES = 3e5;

    // évaluation
    private static final double W_SCORE = num("ai.wscore", 6.0);
    private static final double ENT_MULT = num("ai.went", 1.0);        // multiplicateur du poids de l'entropie
    private static final double THREAT_POW = num("ai.tpow", 3.0);      // exposant de la carte de menace (défense)
    private static final double SONAR_BOAT_FACTOR = num("ai.sbf", 1.25); // poids du bateau sonar dans le risque
    private static final int PLACE_MODE = (int) num("ai.placemode", 2); // 1 : centralité, 2 : prior exact
    private static final double PRIOR_K = num("ai.pk", 15.0);          // poids du prior dans le coût de placement
    private static final double PLACE_NOISE = num("ai.pnoise", 1.5);   // bruit du placement (imprévisibilité)
    private static final double CLUSTER_K = num("ai.pcl", 1.0);        // pénalité des bateaux voisins
    private static final double WIN_VALUE = 100.0;
    private static final double WIN_STEP_BONUS = 5.0;     // gagner plus tôt est mieux
    private static final double MIN_PERCEPT_PROB = 0.01;  // les percepts plus rares ne sont pas développés
    private static final double LOG2 = Math.log(2);
    private static final double BAD = -1e9;

    // Monte-Carlo
    private static final int MC_SAMPLES = (int) num("ai.mcs", 400);
    private static final double MC_MIN_STATES = num("ai.mcmin", 50);
    private static final double MC_MAX_STATES = num("ai.mcmax", 5e5);
    private static final double MC_MARGIN = num("ai.mcmargin", 5.0);
    private static final int MC_POOL = (int) num("ai.mcpool", 10);
    private static final double MC_TRUST = num("ai.mctrust", 0.4);
    private static final double MC_CONTACT_KEEP = 0.85;

    /** Représentants des cases de la grille vide sous les 8 symétries, du plus central au moins central. */
    private static final int[][] REPS = {
        {3, 3}, {2, 3}, {2, 2}, {1, 3}, {1, 2}, {1, 1}, {0, 3}, {0, 2}, {0, 1}, {0, 0}
    };

    /** Coup d'ouverture (état initial : 12 157 688 états). Calculé une seule fois par JVM, puis mémorisé. */
    private static final double INITIAL_STATES = 12157688;
    // Mesuré avec la recherche de profondeur 1 sur les 10 classes de symétrie : sonar au centre (D4).
    private static volatile int[] opening = {1, 3, 3}; // {sonar ? 1 : 0, row, col}

    // =====================================================================================================
    //  État de la partie
    // =====================================================================================================

    private long deadline;
    private double entropyWeight = 1.0;
    private int depthReached;
    private boolean useMaps = true;
    private boolean sonarBoatAlive = true;
    private final Random mcRnd = new Random(20241130L);
    private String mcNote = "";
    private final Map<BeliefState, double[]> cache = new HashMap<>();
    private int errorsPrinted = 0;

    private final boolean[][] fired = new boolean[N][N];
    private List<Cand> lastRanking = new ArrayList<>();
    /** tries[0][r][c] : missiles tirés sur la case ; tries[1][r][c] : sonars centrés sur la case. */
    private final int[][][] tries = new int[2][N][N];
    private static final int MAX_TRIES = 2;

    private static final class SearchTimeout extends RuntimeException {
        private static final long serialVersionUID = 1L;

        SearchTimeout() {
            super(null, null, false, false);
        }
    }

    /** Une attaque candidate et sa valeur. */
    private static final class Cand {
        final Action action;
        final boolean sonar;
        final int r, c;
        double value = BAD;

        Cand(Action action, boolean sonar, int r, int c) {
            this.action = action;
            this.sonar = sonar;
            this.r = r;
            this.c = c;
        }

        String describe() {
            return (sonar ? "SONAR " : "FIRE ") + (char) ('A' + c) + (r + 1);
        }
    }

    private static final Comparator<Cand> BY_VALUE_DESC = (a, b) -> Double.compare(b.value, a.value);

    private static Cand fire(int r, int c) {
        return new Cand(Action.fire(r, c), false, r, c);
    }

    private static Cand sonar(int r, int c) {
        return new Cand(Action.sonar(r, c), true, r, c);
    }

    private void logError(String where, Throwable e) {
        if (errorsPrinted < 5) {
            errorsPrinted++;
            System.err.println("[AI] erreur dans " + where + " : " + e);
            e.printStackTrace();
        }
    }

    // =====================================================================================================
    //  Placement initial
    // =====================================================================================================

    /**
     * Parmi beaucoup de placements aléatoires valides, prend celui de coût minimal : peu de bateaux sur les cases
     * centrales (celles qu'un adversaire qui ne sait rien juge les plus probables et que couvrent le plus de
     * sonars), bateaux non groupés (un seul sonar en révélerait plusieurs), et tous capables de bouger.
     */
    public Placement placeBoats(Config cfg, Random rnd) {
        if (!B_PLACE) return Placement.random(cfg, rnd);
        Placement best = null;
        try {
            double bestScore = Double.POSITIVE_INFINITY;
            for (int t = 0; t < 3000; t++) {
                Placement p = Placement.random(cfg, rnd);
                if (p == null || p.check(cfg) != null) continue;
                Board b = Board.fromPlacement(cfg, p);
                double s = placementCost(b) + rnd.nextDouble() * PLACE_NOISE; // un peu de bruit : imprévisible
                if (s < bestScore) {
                    bestScore = s;
                    best = p;
                }
            }
        } catch (RuntimeException e) {
            logError("placeBoats", e);
        }
        return best != null ? best : Placement.random(cfg, rnd);
    }

    private static volatile double[][] priorMap;

    /** Probabilité a priori (adversaire qui ne sait rien) qu'une case contienne un bateau, calculée une fois. */
    private static double[][] prior() {
        if (priorMap == null) {
            try {
                priorMap = BeliefState.initial(new Config()).getBoatProbabilities();
            } catch (RuntimeException e) {
                return null;
            }
        }
        return priorMap;
    }

    private static double placementCost(Board b) {
        int[] rows = new int[11];
        int[] cols = new int[11];
        int[] owner = new int[11];
        int n = 0;
        double cost = 0;
        for (int i = 0; i < 4; i++) {
            Ship s = b.boat(i);
            for (int k = 0; k < s.length() && n < 11; k++) {
                int r = s.cellRow(k), c = s.cellCol(k);
                rows[n] = r;
                cols[n] = c;
                owner[n] = i;
                n++;
                if (PLACE_MODE == 2 && prior() != null) cost += PRIOR_K * prior()[r][c]; // prior exact de l'adversaire
                else cost += 1 + Math.min(r, N - 1 - r) + Math.min(c, N - 1 - c); // plus c'est central, plus c'est cher
            }
        }
        for (int a = 0; a < n; a++) {
            for (int e = a + 1; e < n; e++) {
                if (owner[a] == owner[e]) continue;
                int d = Math.max(Math.abs(rows[a] - rows[e]), Math.abs(cols[a] - cols[e]));
                if (d <= 1) cost += 1.0 * CLUSTER_K;
                else if (d == 2) cost += 0.4 * CLUSTER_K;
            }
        }
        for (int i = 0; i < 4; i++) {
            if (!(b.canMove(i, 1) || b.canMove(i, -1))) cost += 6;
        }
        return cost;
    }

    // =====================================================================================================
    //  Point d'entrée
    // =====================================================================================================

    public Action findNextMove(GameView view, BeliefState beliefState, BeliefState opponentBeliefState) {
        long start = System.nanoTime();
        deadline = start + BUDGET_NANOS;
        cache.clear();
        depthReached = 0;
        try {
            sonarBoatAlive = !view.myBoard.boat(3).isSunk();
        } catch (RuntimeException e) {
            sonarBoatAlive = true;
        }

        // près de la fin, seul le score compte
        int left = view.actionsLeft();
        if (left <= 4) entropyWeight = 0.0;
        else if (left <= 10) entropyWeight = 0.3 * ENT_MULT;
        else entropyWeight = ENT_MULT;

        Cand pick;
        try {
            pick = chooseAttack(beliefState);
        } catch (Throwable e) {
            logError("chooseAttack", e);
            pick = degenerateAttack(beliefState);
        }
        pick = avoidLoop(pick);
        record(pick);

        Action result = pick.action;
        boolean moved = false;
        if (B_MOVE) {
            try {
                result = chooseMove(view, pick.action, opponentBeliefState);
                moved = result != pick.action;
            } catch (Throwable e) {
                logError("chooseMove", e);
            }
        }
        cache.clear();
        if (DEBUG) {
            System.err.printf("[AI] left=%d etats=%.0f prof=%d %d ms -> %s%s%s (valeur %.2f)%n", left,
                    beliefState.getNbrOfStates(), depthReached, (System.nanoTime() - start) / 1_000_000L,
                    pick.describe(), moved ? " + deplacement" : "", mcNote, pick.value);
        }
        return result;
    }

    private void record(Cand pick) {
        tries[pick.sonar ? 1 : 0][pick.r][pick.c]++;
        if (!pick.sonar) fired[pick.r][pick.c] = true;
    }

    /**
     * Anti-boucle. Après un tir raté, predict() réintroduit la possibilité qu'un bateau se soit déplacé sur la
     * case : la même case reste "probable" et l'IA pourrait tirer indéfiniment dessus (cycle E3, E3, E4...).
     * Une même attaque (même type, même case) n'est donc jouée que MAX_TRIES fois par partie, tant qu'une autre
     * attaque du classement est disponible.
     */
    private Cand avoidLoop(Cand pick) {
        if (tries[pick.sonar ? 1 : 0][pick.r][pick.c] >= MAX_TRIES) {
            for (Cand cd : lastRanking) {
                if (tries[cd.sonar ? 1 : 0][cd.r][cd.c] < MAX_TRIES) return cd;
            }
            for (Cand cd : lastRanking) { // tout a déjà été essayé : on prend la moins jouée
                if (tries[cd.sonar ? 1 : 0][cd.r][cd.c] < tries[pick.sonar ? 1 : 0][pick.r][pick.c]) return cd;
            }
        }
        return pick;
    }

    /** Secours si l'état de croyance est vide ou si la recherche échoue : ne dépend pas de la recherche. */
    private Cand degenerateAttack(BeliefState bs) {
        int br = 3, bc = 3;
        double best = Double.NEGATIVE_INFINITY;
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                double s = ((r + c) % 2 == 0) ? 0.5 : 0.0;
                if (fired[r][c]) s -= 3;
                if (bs != null) {
                    try {
                        if (bs.isHit(r, c)) continue;
                        int[][] d = {{1, 0}, {-1, 0}, {0, 1}, {0, -1}};
                        for (int[] dd : d) {
                            int rr = r + dd[0], cc = c + dd[1];
                            if (rr >= 0 && rr < N && cc >= 0 && cc < N && bs.isHit(rr, cc)) s += 10;
                        }
                    } catch (RuntimeException e) {
                        // ignoré
                    }
                }
                s -= 0.001 * (Math.abs(r - 3) + Math.abs(c - 3));
                if (s > best) {
                    best = s;
                    br = r;
                    bc = c;
                }
            }
        }
        return fire(br, bc);
    }

    // =====================================================================================================
    //  Étape 1 : attaque = recherche AND-OR
    // =====================================================================================================

    private Cand chooseAttack(BeliefState bs) {
        mcNote = "";
        lastRanking = new ArrayList<>();
        Cand best = searchAttack(bs);
        if (B_MC) {
            try {
                best = refineWithMonteCarlo(bs, lastRanking, best);
            } catch (Throwable e) {
                logError("monte carlo", e);
            }
        }
        return best;
    }

    private Cand searchAttack(BeliefState bs) {
        double st = bs.getNbrOfStates();
        if (!(st > 0)) {
            logError("etat de croyance vide", new IllegalStateException("etats = " + st));
            return degenerateAttack(bs);
        }

        List<Cand> cands = orderedCandidates(bs);
        List<Cand> scanned = new ArrayList<>();
        boolean complete = true;
        long t0 = System.nanoTime();

        // profondeur 1 : toutes les attaques candidates, évaluées avec la version rapide (au moins une fois)
        for (Cand cd : cands) {
            if (!scanned.isEmpty() && System.nanoTime() > deadline) {
                complete = false;
                break;
            }
            try {
                cd.value = fastValue(bs, cd.action);
            } catch (RuntimeException e) {
                logError("fastValue", e);
                continue;
            }
            scanned.add(cd);
        }
        if (scanned.isEmpty()) return degenerateAttack(bs);
        scanned.sort(BY_VALUE_DESC);
        lastRanking = scanned;
        Cand best = scanned.get(0);
        depthReached = 1;
        if (!complete || !B_DEEP) return best;

        // approfondissement itératif : profondeur 2, 3 tant que le temps et la taille de l'état le permettent
        long last = System.nanoTime() - t0;
        for (int d = 2; d <= MAX_DEPTH; d++) {
            if (st > DEPTH_MAX_STATES[d]) break;
            long t1 = System.nanoTime();
            if (t1 + 4 * last > deadline) break;
            try {
                int k = Math.min(BEAM[d], scanned.size());
                double bv = Double.NEGATIVE_INFINITY;
                Cand bc = null;
                for (int j = 0; j < k; j++) {
                    double v = andValue(bs, scanned.get(j).action, d);
                    if (v > bv) {
                        bv = v;
                        bc = scanned.get(j);
                    }
                }
                if (bc != null) {
                    best = bc; // seule une profondeur terminée remplace le choix précédent
                    depthReached = d;
                }
            } catch (SearchTimeout e) {
                break;
            } catch (RuntimeException e) {
                logError("recherche profonde", e);
                break;
            }
            last = System.nanoTime() - t1;
        }
        return best;
    }

    /** Noeud OR : meilleure valeur d'attaque avec `depth` attaques restant à jouer. */
    private double orValue(BeliefState bs, int depth) {
        checkTime();
        if (bs.isWon()) return WIN_VALUE + WIN_STEP_BONUS * depth;
        if (!(bs.getNbrOfStates() > 0)) return BAD;

        double[] ce = cacheEntry(bs);
        if (ce != null && !Double.isNaN(ce[depth])) return ce[depth];

        List<Cand> cands = orderedCandidates(bs);
        for (Cand cd : cands) {
            checkTime();
            cd.value = fastValue(bs, cd.action);
        }
        cands.sort(BY_VALUE_DESC);

        double result;
        if (depth <= 1) {
            result = cands.get(0).value;
        } else {
            int k = Math.min(BEAM[depth], cands.size());
            result = BAD;
            for (int j = 0; j < k; j++) {
                result = Math.max(result, andValue(bs, cands.get(j).action, depth));
            }
        }
        if (ce != null) ce[depth] = result;
        return result;
    }

    /** Noeud AND : espérance sur les percepts d'une attaque (profondeur >= 2). */
    private double andValue(BeliefState bs, Action attack, int depth) {
        checkTime();
        Result r = bs.extendsBeliefState(attack);
        if (r.size() == 0) return BAD;
        double v = 0;
        for (int i = 0; i < r.size(); i++) {
            double p = r.getProbability(i);
            if (r.isWon(i)) {
                v += p * (WIN_VALUE + WIN_STEP_BONUS * (depth - 1));
            } else if (p < MIN_PERCEPT_PROB) {
                v += p * leaf(r, i, 0);
            } else {
                checkTime();
                BeliefState child = r.getBeliefState(i).predict(); // l'adversaire peut déplacer un bateau
                v += p * orValue(child, depth - 1);
            }
        }
        return Double.isNaN(v) ? BAD : v;
    }

    /** Valeur attendue des feuilles après une attaque, sans construire les états de croyance. */
    private double fastValue(BeliefState bs, Action attack) {
        Result r = bs.extendsBeliefStateFast(attack);
        if (r.size() == 0) return BAD;
        double v = 0;
        for (int i = 0; i < r.size(); i++) {
            v += r.getProbability(i) * leaf(r, i, 0);
        }
        return Double.isNaN(v) ? BAD : v;
    }

    /** Évaluation de l'état de croyance du percept i. */
    private double leaf(Result r, int i, int depthLeft) {
        if (r.isWon(i)) return WIN_VALUE + WIN_STEP_BONUS * depthLeft;
        double states = r.getNbrOfStates(i);
        if (Double.isNaN(states) || states < 1.0) states = 1.0;
        return W_SCORE * r.getScore(i) - entropyWeight * (Math.log(states) / LOG2);
    }

    private void checkTime() {
        if (System.nanoTime() > deadline) throw new SearchTimeout();
    }

    private double[] cacheEntry(BeliefState bs) {
        if (!B_CACHE || bs.getNbrOfStates() > CACHE_MAX_STATES) return null;
        double[] a = cache.get(bs);
        if (a == null) {
            a = new double[MAX_DEPTH + 1];
            Arrays.fill(a, Double.NaN);
            cache.put(bs, a);
        }
        return a;
    }

    // ---- attaques candidates ----

    /**
     * Les attaques d'un noeud OR : un missile sur chaque case non touchée et, si mon bateau sonar flotte, un sonar
     * sur chaque case (même ensemble que getAttacks). Quand les cartes de probabilités sont abordables, les
     * attaques au résultat certain sont retirées (missile sur une case qui ne peut pas contenir de bateau intact,
     * sonar sur une zone sans incertitude). Sur un grand état de croyance, seules les meilleures sont gardées.
     * Sur l'état initial, une seule case par classe de symétrie. Sonars et missiles sont entrelacés pour qu'un
     * balayage interrompu par le temps couvre les deux.
     */
    private List<Cand> orderedCandidates(BeliefState bs) {
        boolean sonarOk = B_SONAR && sonarBoatAlive && bs.isSonarAvailable();
        double states = bs.getNbrOfStates();
        List<Cand> out = new ArrayList<>();

        if (states > HUGE_STATES) {
            int[] book = opening;
            if (book != null && Math.abs(states - INITIAL_STATES) < 0.5) {
                out.add(book[0] == 1 ? sonar(book[1], book[2]) : fire(book[1], book[2]));
                return out;
            }
            for (int[] rc : REPS) {
                if (sonarOk) out.add(sonar(rc[0], rc[1]));
                out.add(fire(rc[0], rc[1]));
            }
            return out;
        }

        double[][] pi = null, pb = null;
        if (useMaps && states <= BIG_STATES) {
            try {
                pi = bs.getIntactBoatProbabilities();
                pb = bs.getBoatProbabilities();
            } catch (RuntimeException e) {
                logError("cartes de probabilites (desactivees)", e);
                useMaps = false;
                pi = null;
                pb = null;
            }
        }

        // cases ordonnées par distance au centre
        List<Cand> fires = new ArrayList<>(), sonars = new ArrayList<>();
        for (int dist = 0; dist <= 6; dist++) {
            for (int r = 0; r < N; r++) {
                for (int c = 0; c < N; c++) {
                    if (Math.abs(r - 3) + Math.abs(c - 3) != dist) continue;
                    if (sonarOk && (pb == null || sonarUseful(pb, r, c))) sonars.add(sonar(r, c));
                    if (!bs.isHit(r, c) && (pi == null || pi[r][c] > 1e-12)) fires.add(fire(r, c));
                }
            }
        }

        // présélection : sur un grand état, un balayage complet est trop cher
        if (B_PRUNE && pi != null && pb != null && states > PREFILTER_STATES) {
            final double[][] fpi = pi, fpb = pb;
            fires.sort((x, y) -> Double.compare(fpi[y.r][y.c], fpi[x.r][x.c]));
            if (fires.size() > KEEP_FIRE) fires = new ArrayList<>(fires.subList(0, KEEP_FIRE));
            sonars.sort((x, y) -> Double.compare(uncertainty(fpb, y.r, y.c), uncertainty(fpb, x.r, x.c)));
            if (sonars.size() > KEEP_SONAR) sonars = new ArrayList<>(sonars.subList(0, KEEP_SONAR));
        }

        for (int i = 0; i < Math.max(fires.size(), sonars.size()); i++) {
            if (i < sonars.size()) out.add(sonars.get(i));
            if (i < fires.size()) out.add(fires.get(i));
        }
        if (out.isEmpty()) {
            for (int r = 0; r < N; r++) {
                for (int c = 0; c < N; c++) {
                    if (!bs.isHit(r, c)) out.add(fire(r, c));
                }
            }
        }
        if (out.isEmpty()) out.add(fire(3, 3));
        return out;
    }

    /** Incertitude totale de la zone d'un sonar : somme des p(1-p) des cases couvertes. */
    private static double uncertainty(double[][] pb, int r, int c) {
        double u = 0;
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                int rr = r + dr, cc = c + dc;
                if (rr < 0 || rr >= N || cc < 0 || cc >= N) continue;
                u += pb[rr][cc] * (1 - pb[rr][cc]);
            }
        }
        return u;
    }

    private static boolean sonarUseful(double[][] pb, int r, int c) {
        for (int dr = -1; dr <= 1; dr++) {
            for (int dc = -1; dc <= 1; dc++) {
                int rr = r + dr, cc = c + dc;
                if (rr < 0 || rr >= N || cc < 0 || cc >= N) continue;
                double p = pb[rr][cc];
                if (p > 1e-9 && p < 1 - 1e-9) return true;
            }
        }
        return false;
    }

    // =====================================================================================================
    //  Complément Monte-Carlo
    // =====================================================================================================

    private static final long FULL = (1L << (N * N)) - 1;
    private static final long COL0;
    private static final long COL6;
    private static final long[] SONAR_MASK = new long[N * N];

    static {
        long c0 = 0, c6 = 0;
        for (int r = 0; r < N; r++) {
            c0 |= 1L << (r * N);
            c6 |= 1L << (r * N + N - 1);
        }
        COL0 = c0;
        COL6 = c6;
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                long m = 0;
                for (int dr = -1; dr <= 1; dr++) {
                    for (int dc = -1; dc <= 1; dc++) {
                        int rr = r + dr, cc = c + dc;
                        if (rr >= 0 && rr < N && cc >= 0 && cc < N) m |= 1L << (rr * N + cc);
                    }
                }
                SONAR_MASK[r * N + c] = m;
            }
        }
    }

    /**
     * La recherche AND-OR est exacte à 1 ou 2 attaques mais sa fonction d'évaluation n'est qu'une heuristique.
     * Parmi les attaques de valeur proche de la meilleure, on estime ici le nombre attendu d'actions pour couler
     * toute la flotte : tirage de grilles adverses dans l'état de croyance (StateSampler), attaque candidate
     * jouée sur chacune, puis politique simple chasse/cible (contacts sonar, cases voisines d'un touché, cases les
     * plus probables). L'attaque de la recherche reçoit un petit bonus : Monte-Carlo ne la remplace que s'il est
     * clairement en désaccord. Limite : l'adversaire est supposé immobile pendant la simulation.
     */
    private Cand refineWithMonteCarlo(BeliefState bs, List<Cand> ranking, Cand andOrBest) {
        double st = bs.getNbrOfStates();
        if (ranking.isEmpty() || st < MC_MIN_STATES || st > MC_MAX_STATES) return andOrBest;
        long mcDeadline = System.nanoTime() + MC_BUDGET_NANOS;

        StateSampler sampler = new StateSampler(bs);
        if (sampler.isEmpty()) return andOrBest;
        long[][] samples = new long[MC_SAMPLES][];
        long[] keep = new long[MC_SAMPLES];
        int m = 0;
        while (m < MC_SAMPLES && System.nanoTime() < mcDeadline) {
            samples[m] = sampler.sample(mcRnd).clone();
            long k = 0;
            for (int i = 0; i < N * N; i++) {
                if (mcRnd.nextDouble() < MC_CONTACT_KEEP) k |= 1L << i;
            }
            keep[m] = k;
            m++;
        }
        if (m < 30) return andOrBest;

        // politique : cases ordonnées par probabilité de contenir une partie intacte de bateau
        double[][] pi;
        try {
            pi = bs.getIntactBoatProbabilities();
        } catch (RuntimeException e) {
            pi = null;
        }
        long emptyMask = 0;
        final double[] score = new double[N * N];
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                int i = r * N + c;
                score[i] = (pi != null ? pi[r][c] : 0.0) - 0.001 * (Math.abs(r - 3) + Math.abs(c - 3));
                if (pi != null && pi[r][c] <= 1e-12) emptyMask |= 1L << i;
            }
        }
        Integer[] idx = new Integer[N * N];
        for (int i = 0; i < idx.length; i++) idx[i] = i;
        Arrays.sort(idx, (a, b) -> Double.compare(score[b], score[a]));
        int[] huntOrder = new int[N * N];
        for (int i = 0; i < huntOrder.length; i++) huntOrder[i] = idx[i];

        // attaques simulées : le choix de la recherche, puis celles qui sont presque aussi bonnes
        List<Cand> pool = new ArrayList<>();
        pool.add(andOrBest);
        double top = ranking.get(0).value;
        for (Cand cd : ranking) {
            if (pool.size() >= MC_POOL) break;
            if (cd != andOrBest && cd.value >= top - MC_MARGIN) pool.add(cd);
        }

        Cand pick = andOrBest;
        double bestT = Double.POSITIVE_INFINITY;
        for (Cand cd : pool) {
            if (cd != andOrBest && System.nanoTime() > mcDeadline) break;
            double sum = 0;
            for (int j = 0; j < m; j++) sum += rollout(samples[j], cd, huntOrder, emptyMask, keep[j]);
            double t = sum / m;
            if (cd == andOrBest) t -= MC_TRUST;
            if (t < bestT) {
                bestT = t;
                pick = cd;
            }
        }
        if (pick != andOrBest) mcNote = " [MC remplace " + andOrBest.describe() + "]";
        return pick;
    }

    /**
     * Nombre d'actions pour couler toute la flotte de la grille tirée s, en commençant par l'attaque cd.
     * Cases = bits (ligne * 7 + colonne) ; s[0..3] : bateaux, s[4..7] : leurs cases touchées.
     */
    private static double rollout(long[] s, Cand cd, int[] huntOrder, long emptyMask, long keep) {
        long remaining = 0; // cases intactes des bateaux
        long hit = 0;       // cases touchées des bateaux non coulés
        for (int i = 0; i < 4; i++) {
            remaining |= s[i] & ~s[4 + i];
            if (s[4 + i] != 0 && !StateSampler.isSunk(s, i)) hit |= s[4 + i];
        }
        if (remaining == 0) return 0;

        long shot = emptyMask; // cases où la politique ne tirera pas (vides connues ou déjà touchées)
        long known = 0;        // contacts sonar
        int x = cd.r * N + cd.c;
        int turns = 1;         // l'attaque elle-même
        if (cd.sonar) {
            known = SONAR_MASK[x] & remaining & keep;
        } else {
            long b = 1L << x;
            shot |= b;
            if ((remaining & b) != 0) {
                remaining &= ~b;
                hit |= b;
                hit = dropSunk(s, remaining, hit);
            }
        }

        while (remaining != 0 && turns < 150) {
            long b;
            long k = known & remaining & ~shot;
            if (k != 0) {
                b = k & -k;
            } else {
                long t = neighbours(hit) & ~shot;
                if (t != 0) {
                    b = t & -t;
                } else {
                    b = 0;
                    for (int idx : huntOrder) {
                        long bit = 1L << idx;
                        if ((shot & bit) == 0) {
                            b = bit;
                            break;
                        }
                    }
                    if (b == 0) break;
                }
            }
            shot |= b;
            turns++;
            if ((remaining & b) != 0) {
                remaining &= ~b;
                hit |= b;
                hit = dropSunk(s, remaining, hit);
            }
        }
        return remaining == 0 ? turns : turns + 10;
    }

    /** Retire de `hit` les cases des bateaux entièrement touchés (coulés). */
    private static long dropSunk(long[] s, long remaining, long hit) {
        for (int i = 0; i < 4; i++) {
            if ((s[i] & remaining) == 0) hit &= ~s[i];
        }
        return hit;
    }

    /** Cases voisines des cases de m (4 voisins, sans passer d'une ligne à l'autre). */
    private static long neighbours(long m) {
        return (((m << 1) & ~COL0) | ((m >>> 1) & ~COL6) | (m << N) | (m >>> N)) & FULL;
    }

    // =====================================================================================================
    //  Étape 2 : déplacement silencieux
    // =====================================================================================================

    /**
     * Parmi les déplacements permis avec l'attaque choisie, prend celui qui minimise le nombre attendu de
     * nouveaux touchés au prochain missile adverse. L'adversaire est modélisé comme tirant sur les cases qu'il
     * juge les plus probables (probabilité ~ p^3) d'après son propre état de croyance, prédit d'un tour (il contient
     * déjà tous les états atteignables par mon déplacement, quel qu'il soit). On ne bouge que si cela aide
     * strictement.
     */
    private Action chooseMove(GameView view, Action attack, BeliefState opp) {
        List<Action> options = view.myBoard.getMoves(attack);
        if (options == null || options.size() <= 1) return attack;

        double[][] w = threatMap(opp);
        Action best = options.get(0); // l'attaque sans déplacement
        double bestRisk = risk(view.myBoard, w);
        for (int j = 1; j < options.size(); j++) {
            Action a = options.get(j);
            Board b = view.myBoard.afterMove(a);
            double rk = risk(b, w);
            if (rk < bestRisk - 1e-9) {
                bestRisk = rk;
                best = a;
            }
        }
        return best;
    }

    private double[][] threatMap(BeliefState opp) {
        BeliefState b = opp;
        if (opp.getNbrOfStates() < PREDICT_MAX_STATES) {
            try {
                b = opp.predict();
            } catch (RuntimeException e) {
                b = opp;
            }
        }
        double[][] p = b.getIntactBoatProbabilities();
        double[][] w = new double[N][N];
        double sum = 0;
        for (int r = 0; r < N; r++) {
            for (int c = 0; c < N; c++) {
                double x = p[r][c];
                if (Double.isNaN(x) || x < 0) x = 0;
                w[r][c] = Math.pow(x, THREAT_POW);
                sum += w[r][c];
            }
        }
        if (!(sum > 0)) {
            for (int r = 0; r < N; r++) Arrays.fill(w[r], 1.0 / (N * N));
        } else {
            for (int r = 0; r < N; r++) {
                for (int c = 0; c < N; c++) w[r][c] /= sum;
            }
        }
        return w;
    }

    private static double risk(Board b, double[][] w) {
        double total = 0;
        for (int i = 0; i < 4; i++) {
            Ship s = b.boat(i);
            if (s.isSunk()) continue;
            double f = s.isSonarBoat() ? SONAR_BOAT_FACTOR : 1.0; // perdre le bateau sonar coûte aussi le sonar
            for (int k = 0; k < s.length(); k++) {
                if (!s.isDamaged(k)) total += f * w[s.cellRow(k)][s.cellCol(k)];
            }
        }
        return total;
    }
}