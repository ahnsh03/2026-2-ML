// Fixed 30 m test frames. Counts use white and yellow lane pixels inside the valid mask.
const studyCases = [
  {
    "slug": "foggy-fork",
    "title": "Foggy fork",
    "note": "The baseline picks up the inner line. Follow the outer boundary from the lower left toward the fork to see what retraining recovered.",
    "sample_id": "37dbf5746582a83a8609de843b0da163b384a03063257766e08a5eaa3c3502c7",
    "weather": "Foggy",
    "hour": 5,
    "road": "A2256W000124",
    "baseline": {
      "tp": 832,
      "fp": 12,
      "fn": 2506
    },
    "retrained": {
      "tp": 2470,
      "fp": 61,
      "fn": 868
    }
  },
  {
    "slug": "snowy-bend",
    "title": "Snowy bend",
    "note": "The retrained model picks up lane markings on both sides near the car. Check the arrow against the reference: part of its stem is still marked as a lane.",
    "sample_id": "e7061688b804b1b69f173b2c111fa9c88bffcf4b98fff639bb266f142e788b8d",
    "weather": "Snowy",
    "hour": 6,
    "road": "A2256W000546",
    "baseline": {
      "tp": 51,
      "fp": 430,
      "fn": 2857
    },
    "retrained": {
      "tp": 2292,
      "fp": 439,
      "fn": 616
    }
  },
  {
    "slug": "rainy-overpass",
    "title": "Rainy overpass",
    "note": "Watch the white line on the right as the road bends under the overpass. The retrained prediction follows it farther around the bend.",
    "sample_id": "068fc65f6cf78cdcfd54c04a06215c11c4ec810e725da654f235b32b40a0c860",
    "weather": "Rainy",
    "hour": 17,
    "road": "A2256W001094",
    "baseline": {
      "tp": 703,
      "fp": 67,
      "fn": 1307
    },
    "retrained": {
      "tp": 1373,
      "fp": 28,
      "fn": 637
    }
  }
];
