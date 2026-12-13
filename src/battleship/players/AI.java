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
import battleship.engine.Ship;
import battleship.engine.Board;


public final class AI {

    // choix de l'ia qui joue
    private enum Strategie { WILLIAM_andOr, ERIC_andOr, WILLIAM_terminator}

    // choix de la stratégie
    private static final Strategie JOUEUR = Strategie.WILLIAM_andOr;



    // n'oubliez pas d'instancialiser votre classe et de l'ajouter dans l'enum Strategie
    private final WilliamAndOr williamAndOr = new WilliamAndOr();
    private final WilliamTerminator williamTerminator = new WilliamTerminator();
    private final EricAndOr ericAndOr = new EricAndOr();

    // délégation
    public Placement placeBoats(Config cfg, Random rnd) {
        if (JOUEUR == Strategie.ERIC_andOr) {
            return ericAndOr.placeBoats(cfg, rnd);
        }
        if (JOUEUR == Strategie.WILLIAM_terminator) {
            return williamTerminator.placeBoats(cfg, rnd);
        }
        return williamAndOr.placeBoats(cfg, rnd);
    }


    public Action findNextMove(GameView view, BeliefState beliefState, BeliefState opponentBeliefState) {
        if (JOUEUR == Strategie.ERIC_andOr) {
            return ericAndOr.findNextMove(view, beliefState, opponentBeliefState);
        }
        if (JOUEUR == Strategie.WILLIAM_terminator) {
            return williamTerminator.findNextMove(view, beliefState, opponentBeliefState);
        }
        return williamAndOr.findNextMove(view, beliefState, opponentBeliefState);
    }

    /**
     * and-or search de William
     * entièrement écrit à la main
     */
    private static final class WilliamAndOr {

        // constantes (il y en a beaucoup ça fait peur mais je peux les expliquer toutes)
        private static final double GAGNE = 999999; // Il faut juste un nombre plus grand que EVAL (>24)
        private static final double PERDU = -999999; // Il faut juste un nombre plus petit que EVAL (<-5)
        private static final int DEPTH = 1; // nombre d'attaques anticipées (higher is better, but slower)
        private static final boolean PIRECAS = true; //AND node, true = worst case, false = expectation
        private static final boolean NOSONAR = false; // désactive les sonar, pour essayer
        private static final double BPP = log2(49); // bits par point, on a 49 cases, (c'est un presque un magic number)
        private static final boolean HYBRIDE = true; // noeud AND (pire cas en CHASSE), esperence lorsqu'un bateau est touché (remplace PIRECAS)
        private boolean pireCas = PIRECAS; // le mode du noeud AND pour la décision
        private static final double SEUIL = 49*49*49; // leaves évaluées après le tour adverse, si l'incertitude vaut au plus 3 points (log2(N)/BPP <= 3)
        private static final int ESSAIS = 1000; // placements tirés au hasard, on garde le moins soupçonné
        private static final double N_DEPART = 12157688; // nombre d'états au tout début (toutes les grilles possibles)
    
        private enum Eval {
            SCORE, // juste le score
            INFO, // théorie de l'information
            ENTROPIE, // shannon entropy
            SUPERMIX // un super mix des deux (c'est celui qui est utilisé)
        }

        // la fonction d'évalutation qu'on utilise
        private static final Eval EVAL = Eval.SUPERMIX;


        public Placement placeBoats(Config cfg, Random rnd) {
            double[][] prior = BeliefState.initial(cfg).getBoatProbabilities(); // ce que croit un adversaire qui n'a rien vu

            Placement best = Placement.random(cfg, rnd); // au cas où aucun tirage n'est bon
            double bestSoupcon = GAGNE;


            for (int k=0; k<ESSAIS; k++) {
                Placement p = Placement.random(cfg, rnd);
                Board b = Board.fromPlacement(cfg, p);

                if (!peutFuir(b)) { // chaque bateau doit pouvoir se déplacer
                    continue;
                }


                double s = soupcon(b, prior);
                if (s<bestSoupcon) {
                    best = p;
                    bestSoupcon = s;
                }
            }
            return best;
        }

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

                // au premier coup, tourner ou retourner la grille ne change pas la valeur d'une attaque
                // donc on teste juste un triangle de 10 cases : A1-D1, B2-D2, C3-D3, D4 (au lieu de 49)
                if (beliefState.getNbrOfStates() == N_DEPART && !(a.row <= a.col && a.col <= 3)) {
                    continue;
                }

                double v = andSearch(beliefState, a, path, DEPTH);

                if (v > bestValue || best == null) {
                    best = a;
                    bestValue = v;
                }
            }
            return deplacement(view, best, opponentBeliefState); // étape 2 : on ajoute le déplacement silencieux
        }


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

        // déplacement silencieux : parmi mes déplacements (sans déplacement compris)
        // celui qui laisse mes cases là où il me soupçonne le moins
        private static Action deplacement(GameView view, Action attaque, BeliefState opponentBeliefState) {
            double[][] p = opponentBeliefState.getIntactBoatProbabilities(); // selon lui, la proba qu'une fusée touche chaque case

            Action best = attaque;
            double bestSoupcon = GAGNE;



            for (Action m : view.myBoard.getMoves(attaque)) { // le premier : sans déplacement
                double s = soupcon(view.myBoard.afterMove(m), p);
                if (s < bestSoupcon) {
                    best = m;
                    bestSoupcon = s;
                }
            }
            return best;
        }

        // true si chaque bateau peut se déplacer d'une case, dans un sens ou dans l'autre
        private static boolean peutFuir(Board b) {
            for (int i=0; i<b.boatCount(); i++) {
                if (!b.canMove(i, 1) && !b.canMove(i, -1)) {
                    return false;
                }
            }
            return true;
        }

        // ce que l'adversaire soupçonne de ma grille : la somme de ses probabilités sur mes cases pas encore touchées
        private static double soupcon(Board b, double[][] p) {

            double s = 0;
        
            for (int i=0; i<b.boatCount(); i++) {
                Ship ship = b.boat(i);
                for (int j=0; j<ship.length(); j++) {
                    if (!ship.isDamaged(j)) {
                        s += p[ship.cellRow(j)][ship.cellCol(j)];
                    }
                }
            }
            return s;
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

    /**
     * Stratégie William terminator
     */
    private static final class WilliamTerminator {

        // constantes

        public Placement placeBoats(Config cfg, Random rnd) {
            return Placement.random(cfg, rnd); // à remplacer par ton placement
        }

        public Action findNextMove(GameView view, BeliefState beliefState, BeliefState opponentBeliefState) {
            return beliefState.getAttacks().get(0); // à remplacer par ta recherche
        }

        // les méthodes
    }

    /**
     * Stratégie Eric and or + monte carlo
     */
    private static final class EricAndOr {

        // constantes

        public Placement placeBoats(Config cfg, Random rnd) {
            return Placement.random(cfg, rnd); // à remplacer par ton placement
        }

        public Action findNextMove(GameView view, BeliefState beliefState, BeliefState opponentBeliefState) {
            return beliefState.getAttacks().get(0); // à remplacer par ta recherche
        }

        // les méthodes
    }

}
