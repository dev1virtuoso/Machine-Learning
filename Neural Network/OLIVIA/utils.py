"""O.L.I.V.I.A. — shared constants: actions, terrains, weather.

All the numeric values that drive the simulation live in ``config.py`` so they
can be tuned from the command line, a JSON file, or the GUI.  This module only
defines the names / labels of the discrete choices the agents can make and the
environments they fight in.
"""

# ---------------------------------------------------------------------------
# Action space  (10 actions)
# ---------------------------------------------------------------------------
ATTACK = 0          # full-scale assault
DEFEND = 1          # hold ground, minimise losses
FORTIFY = 2         # build defensive works
ECONOMY = 3         # shift manpower into production
RESEARCH = 4        # shift manpower into technology
TECH_TO_MIL = 5     # convert researchers into soldiers
ECON_TO_MIL = 6     # convert workers into soldiers
TRADE = 7           # mutual resource gain (exposed to attack)
PROPAGANDA = 8      # raise morale, relieve pressure
CONSCRIPT = 9       # rapid mobilisation

ACTIONS = list(range(10))
NUM_ACTIONS = len(ACTIONS)

ACTION_NAMES = {
    ATTACK: "Attack",
    DEFEND: "Defend",
    FORTIFY: "Fortify",
    ECONOMY: "Economy",
    RESEARCH: "Research",
    TECH_TO_MIL: "Tech to Military",
    ECON_TO_MIL: "Economy to Military",
    TRADE: "Trade",
    PROPAGANDA: "Propaganda",
    CONSCRIPT: "Conscript",
}

ACTION_SHORT = {
    ATTACK: "Attack",
    DEFEND: "Defend",
    FORTIFY: "Fortify",
    ECONOMY: "Economy",
    RESEARCH: "Research",
    TECH_TO_MIL: "Tech->Mil",
    ECON_TO_MIL: "Econ->Mil",
    TRADE: "Trade",
    PROPAGANDA: "Propaganda",
    CONSCRIPT: "Conscript",
}

# Actions grouped by type for human-friendly summaries.
COMBAT_ACTIONS = (ATTACK, DEFEND, FORTIFY)
ECONOMIC_ACTIONS = (ECONOMY, TRADE, ECON_TO_MIL)
TECH_ACTIONS = (RESEARCH, TECH_TO_MIL)
SOCIAL_ACTIONS = (PROPAGANDA, CONSCRIPT)


# ---------------------------------------------------------------------------
# Terrain  (7 terrains)
# ---------------------------------------------------------------------------
TERRAINS = [
    "Plains",       # open, balanced ground
    "Mountains",    # hard to attack, easy to defend
    "City",         # dense urban terrain, productive
    "Forest",       # concealment, slower movement
    "Desert",       # fast movement, poor economy
    "River",        # natural barrier, fertile
    "Arctic",       # extreme cold, very poor economy
]


# ---------------------------------------------------------------------------
# Weather  (5 weather states)
# ---------------------------------------------------------------------------
WEATHERS = [
    "Clear",    # clear skies
    "Rain",     # steady rain
    "Storm",    # violent storm
    "Fog",      # heavy fog
    "Snow",     # snowfall
]
