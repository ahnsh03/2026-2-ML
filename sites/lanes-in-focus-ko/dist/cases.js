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
      "errors": "assets/r4/SiteA_sunny_h13/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_sunny_h01/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_cloudy_h13/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_cloudy_h01/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_foggy_h13/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_foggy_h01/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_storm_h13/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_storm_h01/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_rainy_h13/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_rainy_h01/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_snowy_h13/after_pixel_errors_overlay.png"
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
      "errors": "assets/r4/SiteA_snowy_h01/after_pixel_errors_overlay.png"
    }
  }
];
