package battleship.players;

import battleship.belief.BeliefState;
import battleship.belief.Result;
import battleship.engine.Action;
import battleship.engine.Config;
import battleship.engine.GameView;
import battleship.engine.Placement;

import java.util.List;
import java.util.Random;
import java.util.ArrayList;

import battleship.engine.Knowledge;

/**
 * YOUR AI. This is the only file you must complete. Your whole AI must be contained in this class: you may add
 * fields, methods and nested classes to it, but no other class outside it. A new AI object is created for each
 * game.
 */
public final class AI {

    // constantes
    private static final double GAGNE = 999999; // Il faut juste un nombre plus grand que EVAL (>24)
    private static final double PERDU = -999999; // Il faut juste un nombre plus petit que EVAL (<-5)
    private static final int DEPTH = 1; // nombre d'attaques anticipées (higher is better, but slower)
    private static final boolean PIRECAS = true; //AND node, true = worst case, false = expectation

    private static final boolean NOSONAR = false; // désactive les sonar, pour essayer
    private static final double BPP = log2(49); // bits par point, on a 49 cases, (c'est un presque un magic number)
    private static final boolean HYBRIDE = true; // noeud AND (pire cas en CHASSE), esperence lorsqu'un bateau est touché (remplace PIRECAS)
    private boolean pireCas = PIRECAS; // le mode du noeud AND pour la décision

    private static final double SEUIL = 49*49*49; // leaves évaluées après le tour adverse, si l'incertitude vaut au plus 3 points (log2(N)/BPP <= 3)

    private enum Eval {
        SCORE, // juste le score
        INFO, // théorie de l'information
        ENTROPIE, // shannon entropy
        SUPERMIX // un super mix des deux
    }

    // la fonction d'évalutation qu'on utilise
    private static final Eval EVAL = Eval.SUPERMIX;


    /**
     * Chooses where to place your boats at the beginning of a game (your fleet and your sonar boat).
     * By default they are placed at random; you may change this.
     */
    public Placement placeBoats(Config cfg, Random rnd) {
        return Placement.random(cfg, rnd);
    }

    /**
     * Chooses your next action: an optional silent move of one of your boats, and an attack (FIRE or SONAR).
     *
     * @param view                your grid (view.myBoard, to choose your silent move with getMoves) and the number
     *                            of actions left before the limit (view.actionsLeft())
     * @param beliefState         your belief state about the opponent's grid: all the states of his grid compatible
     *                            with what you have observed so far
     * @param opponentBeliefState the opponent's belief state about YOUR grid: what he may know about it
     * @return the action to play: an attack (e.g. one of beliefState.getAttacks()), or one of the actions returned
     *         by view.myBoard.getMoves(attack) to add a silent move
     */
    @SuppressWarnings("unused")
    public Action findNextMove(GameView view, BeliefState beliefState, BeliefState opponentBeliefState) {
        
        if (HYBRIDE) { // un bateau touché ne peut plus bouger donc on l'abat
            pireCas = !bateauTouche(view);
        }

        List<BeliefState> path = new ArrayList<>();
        path.add(beliefState);

        Action best = null;
        double bestValue = PERDU;

        for (Action a : beliefState.getAttacks()) {

            if (NOSONAR && a.type == Action.Type.SONAR) { // si jamais NOSONAR == true, ignoré si false
                continue;
            }

            double v = andSearch(beliefState, a, path, DEPTH);

            if (v > bestValue || best == null) {
                best = a;
                bestValue = v;
            }
        }
        return best;
    }

    /** or search implementation 
     * 
     * @param beliefState
     * @param path
     * @param depth
     * 
     * @return
    */
    // H_MINIMAX(s,d) quand PLAYER(s) = MAX, je choisis mon attaque
    private double orSearch(BeliefState beliefState, List<BeliefState> path, int depth) {

        if (beliefState.isWon()) { // état terminal, la partie est gagnée
            return GAGNE;
        }

        if (path.contains(beliefState)) { // diapo AND-OR, déjà sur le chemin, échec
            return PERDU;
        }

        if (depth == 0) { // CUTOFF_TEST(s, d)
            return eval(beliefState.getScore(), beliefState.getNbrOfStates()); // EVAL(s)
        }

        path.add(beliefState);
        double best = PERDU;
        for (Action a : beliefState.getAttacks()) { // max sur a dans ACTIONS(s)
            best = Math.max(best, andSearch(beliefState, a, path, depth));
        }
        path.remove(path.size()-1);

        return best;
    }

    // H_MINIMAX(RESULT(s,a), d+1) quand PLAYER = MIN, la valeur de l'attaque a, sur tous ses percepts
    private double andSearch(BeliefState beliefState, Action a, List<BeliefState> path, int depth) {

        double pire = GAGNE; // le minimum part du plus grand nombre possible
        double expectation = 0; // la somme part de 0
        double entropie = 0; // H = - la somme des p_i*log2(p_i)

        // CUTOFF_TEST, les fils sont à la profondeur limite, on les évalue avec le résultat rapide
        if (depth == 1 && (EVAL == Eval.ENTROPIE || beliefState.getNbrOfStates() > SEUIL)) {
            Result r = beliefState.extendsBeliefStateFast(a);

            for (int i=0; i<r.size(); i++) { // pour chaque percept i
                double v;
                if (r.isWon(i)) { // état terminal, la partie est gagnée
                    v = GAGNE;
                }
                else {
                    v = eval(r.getScore(i), r.getNbrOfStates(i)); // EVAL(s_i)
                }

                pire = Math.min(pire, v); // min sur les percepts
                expectation += r.getProbability(i)*v; // ou espérance, somme des p_i*v_i

                double p = r.getProbability(i);
                entropie = entropie - p*log2(p);
            }

            if (EVAL == Eval.ENTROPIE) {
                return entropie;
            }

            if (pireCas) {
                return pire; // ligne MIN de la diapo
            }
            else {
                return expectation; // expectiminimax, noeud de hasard
            }
        }

        Result r = beliefState.extendsBeliefState(a); // RESULT(s,a) un état de croyance par percept

        for (int i=0; i<r.size(); i++) { // pour chaque percept i
            BeliefState s = r.getBeliefState(i);

            if (!s.isWon()) { // tour de l'adversaire, il peut déplacer un bateau
                s = s.predict();
            }

            double v = orSearch(s, path, depth-1); // H_MINIMAX(RESULT(s,a), d+1)

            if (v == PERDU) { // diapo AND-OR, si plan_i = échec
                return PERDU;
            }

            pire = Math.min(v, pire); // min sur les percepts
            expectation += r.getProbability(i)*v; // ou espérance, somme des p_i*v_i
        }
        if (pireCas) {
            return pire; // ligne MIN de la diapo
        }
        else {
            return expectation; // expectiminimax, noeud de hasard
        }
    }

    // true si un bateau adverse est touché mais pas coulé, donc on le coule
    private static boolean bateauTouche(GameView view) {

        Knowledge knowledge = view.knowledge();
        for (int r=0; r<view.config.size; r++) {
            for (int c=0; c<view.config.size; c++) {
                if (knowledge.state(r,c) == Knowledge.HIT) {

                    return true;

                }
            }
        }

        return false;
    }

    // helper function pour log2
    private static double log2(double x) {
        return Math.log(x)/Math.log(2);
    }


    private static double eval(int score, double nState) {
        switch (EVAL) { // on utilise plusieurs fonctions d'évaluation et les benchmarker
            case SCORE:
                return score;
            case INFO:
                return -log2(nState);
            case SUPERMIX:
                return score-log2(nState)/BPP;
            default:
                return 0;
        }
    }

}
