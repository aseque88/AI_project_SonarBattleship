
package battleship.players;

import battleship.belief.BeliefState;
import battleship.belief.BeliefTracker;
import battleship.engine.Action;
import battleship.engine.Config;
import battleship.engine.GameView;
import battleship.engine.Placement;

import java.util.Random;

/**
 * Connects V2AI to the game.
 *
 * Maintains:
 * - our belief about the opponent's grid;
 * - the opponent's belief about our grid.
 */
public final class V2AIPlayer implements Player {

    private V2AI ai;

    private BeliefTracker mine;
    private BeliefTracker his;

    private int me = -1;

    @Override
    public String name() {
        return "V2AI";
    }

    @Override
    public Placement placeShips(Config cfg, Random rnd) {
        ai = new V2AI();

        mine = null;
        his = null;
        me = -1;

        return ai.placeBoats(cfg, rnd);
    }

    @Override
    public Action chooseAction(GameView view) {

        if (ai == null) {
            ai = new V2AI();
        }

        // Initialize both belief trackers at the start of a game.
        if (mine == null || me != view.me) {

            me = view.me;

            mine = new BeliefTracker(view.config, me);
            his = new BeliefTracker(view.config, 1 - me);
        }

        // Our belief about the opponent's grid.
        BeliefState belief = mine.update(view.history)
                .withSonarAvailable(view.mySonarAvailable);

        // The opponent's belief about our grid.
        BeliefState opponentBelief = his.update(view.history)
                .withSonarAvailable(view.opponentSonarAvailable);

        // Call the original AI algorithm.
        return ai.findNextMove(
                view,
                belief,
                opponentBelief
        );
    }
}
