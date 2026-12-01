"""Static team info: arena coordinates, time zones, conferences, name mappings."""
import math

# abbr: (lat, lon, utc_offset_standard, conference)
TEAMS = {
    "ATL": (33.757, -84.396, -5, "E"), "BOS": (42.366, -71.062, -5, "E"), "BKN": (40.683, -73.976, -5, "E"),
    "CHA": (35.225, -80.839, -5, "E"), "CHI": (41.881, -87.674, -6, "E"), "CLE": (41.496, -81.688, -5, "E"),
    "DAL": (32.790, -96.810, -6, "W"), "DEN": (39.749, -105.008, -7, "W"), "DET": (42.341, -83.055, -5, "E"),
    "GSW": (37.768, -122.388, -8, "W"), "HOU": (29.751, -95.362, -6, "W"), "IND": (39.764, -86.156, -5, "E"),
    "LAC": (33.945, -118.341, -8, "W"), "LAL": (34.043, -118.267, -8, "W"), "MEM": (35.138, -90.051, -6, "W"),
    "MIA": (25.781, -80.188, -5, "E"), "MIL": (43.045, -87.917, -6, "E"), "MIN": (44.979, -93.276, -6, "W"),
    "NOP": (29.949, -90.082, -6, "W"), "NYK": (40.751, -73.993, -5, "E"), "OKC": (35.463, -97.515, -6, "W"),
    "ORL": (28.539, -81.384, -5, "E"), "PHI": (39.901, -75.172, -5, "E"), "PHX": (33.446, -112.071, -7, "W"),
    "POR": (45.532, -122.667, -8, "W"), "SAC": (38.580, -121.500, -8, "W"), "SAS": (29.427, -98.438, -6, "W"),
    "TOR": (43.643, -79.379, -5, "E"), "UTA": (40.768, -111.901, -7, "W"), "WAS": (38.898, -77.021, -5, "E"),
}
HIGH_ALTITUDE = {"DEN", "UTA"}

# historical / other-source abbreviations -> current NBA.com abbreviation
ALIASES = {
    "NOH": "NOP", "NJN": "BKN", "SEA": "OKC", "CHH": "CHA", "PHO": "PHX", "GS": "GSW", "NY": "NYK", "NO": "NOP",
    "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "BRK": "BKN", "CHO": "CHA", "NOK": "NOP",
}

FULL_NAMES = {
    "ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets",
    "CHI": "Chicago Bulls", "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets",
    "DET": "Detroit Pistons", "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers",
    "LAC": "LA Clippers", "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat",
    "MIL": "Milwaukee Bucks", "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans",
    "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder", "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers",
    "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers", "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs",
    "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards",
}


def norm(abbr: str) -> str:
    a = str(abbr).upper().strip()
    return ALIASES.get(a, a)


def km(a: str, b: str) -> float:
    if a == b:
        return 0.0
    la1, lo1, _, _ = TEAMS[a]; la2, lo2, _, _ = TEAMS[b]
    p1, p2 = math.radians(la1), math.radians(la2)
    dp, dl = p2 - p1, math.radians(lo2 - lo1)
    h = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * 6371 * math.asin(math.sqrt(h))


def tz(a: str) -> int:
    return TEAMS[a][2]


def conf(a: str) -> str:
    return TEAMS[a][3]

TZ_NAME = {-5: "America/New_York", -6: "America/Chicago", -7: "America/Denver", -8: "America/Los_Angeles"}


def tz_name(a: str) -> str:
    return "America/Phoenix" if a == "PHX" else TZ_NAME[TEAMS[a][2]]


CITY = {"ATL": "Atlanta", "BOS": "Boston", "BKN": "Brooklyn", "CHA": "Charlotte", "CHI": "Chicago", "CLE": "Cleveland",
        "DAL": "Dallas", "DEN": "Denver", "DET": "Detroit", "GSW": "San Francisco", "HOU": "Houston", "IND": "Indianapolis",
        "LAC": "Inglewood", "LAL": "Los Angeles", "MEM": "Memphis", "MIA": "Miami", "MIL": "Milwaukee", "MIN": "Minneapolis",
        "NOP": "New Orleans", "NYK": "New York", "OKC": "Oklahoma City", "ORL": "Orlando", "PHI": "Philadelphia",
        "PHX": "Phoenix", "POR": "Portland", "SAC": "Sacramento", "SAS": "San Antonio", "TOR": "Toronto", "UTA": "Salt Lake City",
        "WAS": "Washington"}

# primary / secondary team colours (hex) for the jumbotron
COLORS = {"ATL": ("#E03A3E", "#C1D32F"), "BOS": ("#007A33", "#BA9653"), "BKN": ("#FFFFFF", "#777D84"), "CHA": ("#1D1160", "#00788C"),
          "CHI": ("#CE1141", "#FFFFFF"), "CLE": ("#860038", "#FDBB30"), "DAL": ("#00538C", "#B8C4CA"), "DEN": ("#0E2240", "#FEC524"),
          "DET": ("#C8102E", "#1D42BA"), "GSW": ("#1D428A", "#FFC72C"), "HOU": ("#CE1141", "#C4CED4"), "IND": ("#002D62", "#FDBB30"),
          "LAC": ("#C8102E", "#1D428A"), "LAL": ("#552583", "#FDB927"), "MEM": ("#5D76A9", "#F5B112"), "MIA": ("#98002E", "#F9A01B"),
          "MIL": ("#00471B", "#EEE1C6"), "MIN": ("#236192", "#78BE20"), "NOP": ("#0C2340", "#C8102E"), "NYK": ("#006BB6", "#F58426"),
          "OKC": ("#007AC1", "#EF3B24"), "ORL": ("#0077C0", "#C4CED4"), "PHI": ("#006BB6", "#ED174C"), "PHX": ("#1D1160", "#E56020"),
          "POR": ("#E03A3E", "#FFFFFF"), "SAC": ("#5A2D81", "#63727A"), "SAS": ("#C4CED4", "#000000"), "TOR": ("#CE1141", "#A1A1A4"),
          "UTA": ("#002B5C", "#F9A01B"), "WAS": ("#002B5C", "#E31837")}
