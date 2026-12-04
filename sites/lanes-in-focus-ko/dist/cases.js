const studyCases = [
  {
    "case": "SiteA_sunny_h13",
    "title": "맑은 낮",
    "weather": "맑음",
    "hour": 13,
    "parent_iou": 0.8069686411149826,
    "child_iou": 0.8053691275167785,
    "lane_GT_pixels": 5449,
    "layers": {
      "rgb": "assets/r4/SiteA_sunny_h13/RGB.png",
      "parent": "assets/r4/SiteA_sunny_h13/before_lane_overlay.png",
      "child": "assets/r4/SiteA_sunny_h13/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_sunny_h13/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_sunny_h13/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_sunny_h13/v6.png",
      "r3": "assets/v6-r3/SiteA_sunny_h13/r3.png",
      "r3errors": "assets/v6-r3/SiteA_sunny_h13/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.7806718160589187,
        "fp": 118,
        "fn": 1103,
        "tp": 4346
      },
      "r3": {
        "iou": 0.8069686411149826,
        "fp": 291,
        "fn": 817,
        "tp": 4632
      }
    }
  },
  {
    "case": "SiteA_sunny_h01",
    "title": "맑은 밤",
    "weather": "맑음",
    "hour": 1,
    "parent_iou": 0.6345648748030117,
    "child_iou": 0.6497155662816756,
    "lane_GT_pixels": 5340,
    "layers": {
      "rgb": "assets/r4/SiteA_sunny_h01/RGB.png",
      "parent": "assets/r4/SiteA_sunny_h01/before_lane_overlay.png",
      "child": "assets/r4/SiteA_sunny_h01/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_sunny_h01/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_sunny_h01/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_sunny_h01/v6.png",
      "r3": "assets/v6-r3/SiteA_sunny_h01/r3.png",
      "r3errors": "assets/v6-r3/SiteA_sunny_h01/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.07872101720269259,
        "fp": 8,
        "fn": 4919,
        "tp": 421
      },
      "r3": {
        "iou": 0.6345648748030117,
        "fp": 371,
        "fn": 1716,
        "tp": 3624
      }
    }
  },
  {
    "case": "SiteA_cloudy_h13",
    "title": "흐린 낮",
    "weather": "흐림",
    "hour": 13,
    "parent_iou": 0.8104002859185132,
    "child_iou": 0.8096666078673488,
    "lane_GT_pixels": 5304,
    "layers": {
      "rgb": "assets/r4/SiteA_cloudy_h13/RGB.png",
      "parent": "assets/r4/SiteA_cloudy_h13/before_lane_overlay.png",
      "child": "assets/r4/SiteA_cloudy_h13/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_cloudy_h13/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_cloudy_h13/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_cloudy_h13/v6.png",
      "r3": "assets/v6-r3/SiteA_cloudy_h13/r3.png",
      "r3errors": "assets/v6-r3/SiteA_cloudy_h13/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.7886435331230284,
        "fp": 85,
        "fn": 1054,
        "tp": 4250
      },
      "r3": {
        "iou": 0.8104002859185132,
        "fp": 292,
        "fn": 769,
        "tp": 4535
      }
    }
  },
  {
    "case": "SiteA_cloudy_h01",
    "title": "흐린 밤",
    "weather": "흐림",
    "hour": 1,
    "parent_iou": 0.6489473684210526,
    "child_iou": 0.6588438308886971,
    "lane_GT_pixels": 5323,
    "layers": {
      "rgb": "assets/r4/SiteA_cloudy_h01/RGB.png",
      "parent": "assets/r4/SiteA_cloudy_h01/before_lane_overlay.png",
      "child": "assets/r4/SiteA_cloudy_h01/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_cloudy_h01/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_cloudy_h01/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_cloudy_h01/v6.png",
      "r3": "assets/v6-r3/SiteA_cloudy_h01/r3.png",
      "r3errors": "assets/v6-r3/SiteA_cloudy_h01/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.1099437148217636,
        "fp": 7,
        "fn": 4737,
        "tp": 586
      },
      "r3": {
        "iou": 0.6489473684210526,
        "fp": 377,
        "fn": 1624,
        "tp": 3699
      }
    }
  },
  {
    "case": "SiteA_foggy_h13",
    "title": "안개 낀 낮",
    "weather": "안개",
    "hour": 13,
    "parent_iou": 0.8123486682808717,
    "child_iou": 0.8088812980358668,
    "lane_GT_pixels": 5474,
    "layers": {
      "rgb": "assets/r4/SiteA_foggy_h13/RGB.png",
      "parent": "assets/r4/SiteA_foggy_h13/before_lane_overlay.png",
      "child": "assets/r4/SiteA_foggy_h13/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_foggy_h13/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_foggy_h13/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_foggy_h13/v6.png",
      "r3": "assets/v6-r3/SiteA_foggy_h13/r3.png",
      "r3errors": "assets/v6-r3/SiteA_foggy_h13/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.7861771058315334,
        "fp": 82,
        "fn": 1106,
        "tp": 4368
      },
      "r3": {
        "iou": 0.8123486682808717,
        "fp": 308,
        "fn": 777,
        "tp": 4697
      }
    }
  },
  {
    "case": "SiteA_foggy_h01",
    "title": "안개 낀 밤",
    "weather": "안개",
    "hour": 1,
    "parent_iou": 0.5513464991023339,
    "child_iou": 0.5836879432624114,
    "lane_GT_pixels": 5349,
    "layers": {
      "rgb": "assets/r4/SiteA_foggy_h01/RGB.png",
      "parent": "assets/r4/SiteA_foggy_h01/before_lane_overlay.png",
      "child": "assets/r4/SiteA_foggy_h01/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_foggy_h01/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_foggy_h01/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_foggy_h01/v6.png",
      "r3": "assets/v6-r3/SiteA_foggy_h01/r3.png",
      "r3errors": "assets/v6-r3/SiteA_foggy_h01/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.12243374393430384,
        "fp": 9,
        "fn": 4693,
        "tp": 656
      },
      "r3": {
        "iou": 0.5513464991023339,
        "fp": 221,
        "fn": 2278,
        "tp": 3071
      }
    }
  },
  {
    "case": "SiteA_storm_h13",
    "title": "폭풍우 치는 낮",
    "weather": "폭풍우",
    "hour": 13,
    "parent_iou": 0.7892535392535392,
    "child_iou": 0.7896075003972668,
    "lane_GT_pixels": 5724,
    "layers": {
      "rgb": "assets/r4/SiteA_storm_h13/RGB.png",
      "parent": "assets/r4/SiteA_storm_h13/before_lane_overlay.png",
      "child": "assets/r4/SiteA_storm_h13/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_storm_h13/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_storm_h13/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_storm_h13/v6.png",
      "r3": "assets/v6-r3/SiteA_storm_h13/r3.png",
      "r3errors": "assets/v6-r3/SiteA_storm_h13/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.734558448187851,
        "fp": 153,
        "fn": 1407,
        "tp": 4317
      },
      "r3": {
        "iou": 0.7892535392535392,
        "fp": 492,
        "fn": 818,
        "tp": 4906
      }
    }
  },
  {
    "case": "SiteA_storm_h01",
    "title": "폭풍우 치는 밤",
    "weather": "폭풍우",
    "hour": 1,
    "parent_iou": 0.6297255308130503,
    "child_iou": 0.6329156789705385,
    "lane_GT_pixels": 5449,
    "layers": {
      "rgb": "assets/r4/SiteA_storm_h01/RGB.png",
      "parent": "assets/r4/SiteA_storm_h01/before_lane_overlay.png",
      "child": "assets/r4/SiteA_storm_h01/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_storm_h01/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_storm_h01/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_storm_h01/v6.png",
      "r3": "assets/v6-r3/SiteA_storm_h01/r3.png",
      "r3errors": "assets/v6-r3/SiteA_storm_h01/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.093841642228739,
        "fp": 7,
        "fn": 4937,
        "tp": 512
      },
      "r3": {
        "iou": 0.6297255308130503,
        "fp": 344,
        "fn": 1801,
        "tp": 3648
      }
    }
  },
  {
    "case": "SiteA_rainy_h13",
    "title": "비 오는 낮",
    "weather": "비",
    "hour": 13,
    "parent_iou": 0.8016145654414291,
    "child_iou": 0.8004062976130015,
    "lane_GT_pixels": 5498,
    "layers": {
      "rgb": "assets/r4/SiteA_rainy_h13/RGB.png",
      "parent": "assets/r4/SiteA_rainy_h13/before_lane_overlay.png",
      "child": "assets/r4/SiteA_rainy_h13/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_rainy_h13/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_rainy_h13/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_rainy_h13/v6.png",
      "r3": "assets/v6-r3/SiteA_rainy_h13/r3.png",
      "r3errors": "assets/v6-r3/SiteA_rainy_h13/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.7424862173217144,
        "fp": 125,
        "fn": 1323,
        "tp": 4175
      },
      "r3": {
        "iou": 0.8016145654414291,
        "fp": 324,
        "fn": 831,
        "tp": 4667
      }
    }
  },
  {
    "case": "SiteA_rainy_h01",
    "title": "비 오는 밤",
    "weather": "비",
    "hour": 1,
    "parent_iou": 0.6392947103274559,
    "child_iou": 0.6379564434255772,
    "lane_GT_pixels": 5550,
    "layers": {
      "rgb": "assets/r4/SiteA_rainy_h01/RGB.png",
      "parent": "assets/r4/SiteA_rainy_h01/before_lane_overlay.png",
      "child": "assets/r4/SiteA_rainy_h01/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_rainy_h01/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_rainy_h01/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_rainy_h01/v6.png",
      "r3": "assets/v6-r3/SiteA_rainy_h01/r3.png",
      "r3errors": "assets/v6-r3/SiteA_rainy_h01/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.09546109510086455,
        "fp": 2,
        "fn": 5020,
        "tp": 530
      },
      "r3": {
        "iou": 0.6392947103274559,
        "fp": 405,
        "fn": 1743,
        "tp": 3807
      }
    }
  },
  {
    "case": "SiteA_snowy_h13",
    "title": "눈 오는 낮",
    "weather": "눈",
    "hour": 13,
    "parent_iou": 0.7913223140495868,
    "child_iou": 0.7904140182099295,
    "lane_GT_pixels": 5357,
    "layers": {
      "rgb": "assets/r4/SiteA_snowy_h13/RGB.png",
      "parent": "assets/r4/SiteA_snowy_h13/before_lane_overlay.png",
      "child": "assets/r4/SiteA_snowy_h13/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_snowy_h13/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_snowy_h13/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_snowy_h13/v6.png",
      "r3": "assets/v6-r3/SiteA_snowy_h13/r3.png",
      "r3errors": "assets/v6-r3/SiteA_snowy_h13/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.7566331198536139,
        "fp": 108,
        "fn": 1222,
        "tp": 4135
      },
      "r3": {
        "iou": 0.7913223140495868,
        "fp": 451,
        "fn": 761,
        "tp": 4596
      }
    }
  },
  {
    "case": "SiteA_snowy_h01",
    "title": "눈 오는 밤",
    "weather": "눈",
    "hour": 1,
    "parent_iou": 0.49093217265143274,
    "child_iou": 0.5332385353714895,
    "lane_GT_pixels": 5310,
    "layers": {
      "rgb": "assets/r4/SiteA_snowy_h01/RGB.png",
      "parent": "assets/r4/SiteA_snowy_h01/before_lane_overlay.png",
      "child": "assets/r4/SiteA_snowy_h01/after_lane_overlay.png",
      "gt": "assets/r4/SiteA_snowy_h01/GT_lane_overlay.png",
      "errors": "assets/r4/SiteA_snowy_h01/after_pixel_errors_overlay.png",
      "v6": "assets/v6-r3/SiteA_snowy_h01/v6.png",
      "r3": "assets/v6-r3/SiteA_snowy_h01/r3.png",
      "r3errors": "assets/v6-r3/SiteA_snowy_h01/r3errors.png"
    },
    "pair": {
      "v6": {
        "iou": 0.11957950065703023,
        "fp": 17,
        "fn": 4673,
        "tp": 637
      },
      "r3": {
        "iou": 0.49093217265143274,
        "fp": 204,
        "fn": 2603,
        "tp": 2707
      }
    }
  }
];
