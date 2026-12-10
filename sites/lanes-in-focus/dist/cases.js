// Source: sites/curve/retraining-scenes.json (30 m fixed test).
const studyCases = [
  {
    "slug": "foggy-road-split",
    "title": "Foggy road split",
    "note": "Look left of the yellow line. The baseline misses the outer boundary and the nearest white dash. The retrained model traces both as the road splits.",
    "sample_id": "0bb6fe1b36ff0613315e9b937005e205f3073a8b7e5a438664aec35e65b74661",
    "road": "A2256W000124",
    "weather": "Foggy",
    "hour": 8,
    "baseline_counts": {
      "tp": 1639,
      "fp": 31,
      "fn": 471
    },
    "retrained_counts": {
      "tp": 1960,
      "fp": 43,
      "fn": 150
    }
  },
  {
    "slug": "snowy-arrows",
    "title": "Snowy morning",
    "note": "Look at the straight arrow just above the hood. The baseline marks its stem as a lane. The retrained model leaves the arrow clear and keeps the lane line beside it.",
    "sample_id": "b4466e06bdbcf9cb801d755f80fbf4e176abdb268416833cb2966993196e008e",
    "road": "A2256W001094",
    "weather": "Snowy",
    "hour": 8,
    "baseline_counts": {
      "tp": 1268,
      "fp": 715,
      "fn": 334
    },
    "retrained_counts": {
      "tp": 1372,
      "fp": 32,
      "fn": 230
    }
  },
  {
    "slug": "foggy-bend",
    "title": "Before dawn in fog",
    "note": "Watch the outer lines on both sides of the headlights. The baseline picks up the inner markings, while the retrained model also traces the left and right boundaries.",
    "sample_id": "20b87605389a3b63ab2ccffcd2a6433b662eb6b10d34ee2da98f98788fc3ea2c",
    "road": "A2256W000124",
    "weather": "Foggy",
    "hour": 4,
    "baseline_counts": {
      "tp": 815,
      "fp": 11,
      "fn": 2582
    },
    "retrained_counts": {
      "tp": 2680,
      "fp": 44,
      "fn": 717
    }
  },
  {
    "slug": "clear-sunset",
    "title": "Clear sunset",
    "note": "The baseline paints a strip of the hood reflection. The retrained model clears that strip and follows the right edge around the bend.",
    "sample_id": "bfdf0629a6881b11719027882b0f4b43c7e864c0263a444594794683e5bddd16",
    "road": "A2256W001094",
    "weather": "Sunny",
    "hour": 18,
    "baseline_counts": {
      "tp": 901,
      "fp": 811,
      "fn": 715
    },
    "retrained_counts": {
      "tp": 1394,
      "fp": 29,
      "fn": 222
    }
  },
  {
    "slug": "stormy-overpass",
    "title": "Stormy morning",
    "note": "Follow the line beside the left guardrail toward the overpass. The retrained model traces it much closer to the car and picks up the short dash ahead.",
    "sample_id": "30d0953ebed2ed1fe8c72250e08cd49e72f9b67c513108fe7f88ff64324c221c",
    "road": "A2256W001094",
    "weather": "Storm",
    "hour": 10,
    "baseline_counts": {
      "tp": 846,
      "fp": 158,
      "fn": 1127
    },
    "retrained_counts": {
      "tp": 1646,
      "fp": 124,
      "fn": 327
    }
  },
  {
    "slug": "rainy-night",
    "title": "Rainy night",
    "note": "The baseline picks up the two markings in the headlights. The retrained model extends the left curve toward the car and finds the right edge in the dark.",
    "sample_id": "f055e070ab673536df88a6298c1f3bf7bbfcea27c87e1118ce369f15f0707dfc",
    "road": "A2256W000124",
    "weather": "Rainy",
    "hour": 3,
    "baseline_counts": {
      "tp": 863,
      "fp": 19,
      "fn": 2024
    },
    "retrained_counts": {
      "tp": 2260,
      "fp": 41,
      "fn": 627
    }
  }
];
