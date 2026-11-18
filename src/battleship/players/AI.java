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

/**
 * YOUR AI. This is the only file you must complete. Your whole AI must be contained in this class: you may add
 * fields, methods and nested classes to it, but no other class outside it. A new AI object is created for each
 * game.
 */
public final class AI {

    // constantes
    private static final double GAGNE = 9999; // Il faut juste un nombre plus grand que EVAL (>24)
    private static final double PERDU = -9999; // Il faut juste un nombre plus petit que EVAL (<-5)
    private static final long CLOCK = 3000; // 3 secondes par action en ms
    private static final int DEPTH = 1; // nombre d'attaques anticipées (higher is better, but slower)
    private static final boolean PIRECAS = true; //AND node, true = worst case, false = expectation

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
    public Action findNextMove(GameView view, BeliefState beliefState, BeliefState opponentBeliefState) {
        
        List<BeliefState> path = new ArrayList<>();
        path.add(beliefState);

        Action best = null;
        double bestValue = PERDU;

        for (Action a : beliefState.getAttacks()) {
            double v = andSearch(beliefState, a, path, DEPTH);

            if (v > bestValue || best == null) {
                best = a;
                bestValue = v;
            }
        }
        return best;


        return Action.fire(0, 0);
    }

    /** or search implementation 
     * 
     * @param beliefState
     * @param path
     * @param depth
     * 
     * @return
    */
    private double orSearch(BeliefState beliefState, List<BeliefState> path, int depth) {

        if (beliefState.isWon()) {
            return GAGNE + beliefState.getScore();
        }

        if (path.contains(beliefState)) {
            return PERDU;
        }

        if (depth == 0) {
            return eval(beliefState.getScore(), beliefState.getNbrOfStates());
        }

        path.add(beliefState);
        double best = PERDU;
        for (Action a : beliefState.getAttacks()) {
            best = Math.max(best, andSearch(beliefState, a, path, depth));
        }
        path.remove(path.size()-1);

        return best;
    }

    private double andSearch(BeliefState beliefState, Action a, List<BeliefState> path, int depth) {
        
        double pire = GAGNE;
        double expectation = 0;

        // résultat rapide
        if (depth == 1) {
            Result r = beliefState.extendsBeliefStateFast(a);

            for (int i=0; i<r.size(); i++) {
                double v;
                if (r.isWon(i)) {
                    v = GAGNE;
                }
                else {
                    v = eval(r.getScore(i), r.getNbrOfStates(i));
                }

                pire = Math.min(pire, v);
                expectation += r.getProbability(i)*v;
            }

            if (PIRECAS) {
                return pire;
            }
            else {
                return expectation;
            }
        }
        

        Result r = beliefState.extendsBeliefState(a); //results(s,a)

        for (int i=0; i<r.size(); i++) {
            BeliefState s = r.getBeliefState(i);

            if (!s.isWon()) { // l'adversaire peut déplacer un bateau
                s = s.predict();
            }

            double v = orSearch(s, path, depth-1);

            if (v == PERDU) {
                return PERDU;
            }

            pire = Math.min(v, pire);
            expectation += r.getProbability(i)*v;
        }
        
        if (PIRECAS) {
            return pire;
        }
        else {
            return expectation;
        }

        }
    }



    private static double eval(int score, double nState) {
        switch () // on utilise plusieurs fonctions d'évaluation et les benchmarker
    }
}
