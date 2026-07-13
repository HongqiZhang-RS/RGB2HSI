import json
from tqdm import tqdm


def filter_coco_by_class(original_json, target_class, output_json):
    # 加载原始标注文件
    with open(original_json, 'r') as f:
        coco_data = json.load(f)

    # 查找目标类别的ID[1,7](@ref)
    target_category = next((cat for cat in coco_data['categories'] if cat['name'] == target_class), None)
    if not target_category:
        raise ValueError(f"Category '{target_class}' not found in categories")
    target_id = target_category['id']

    # 构建有效标注和图片ID集合[2,4](@ref)
    valid_annotations = []
    valid_image_ids = set()

    # 第一遍过滤：筛选目标类别的标注
    for ann in tqdm(coco_data['annotations'], desc="Filtering annotations"):
        if ann['category_id'] == target_id:
            valid_annotations.append(ann)
            valid_image_ids.add(ann['image_id'])

    # 第二遍过滤：筛选包含有效标注的图片[1](@ref)
    valid_images = [img for img in tqdm(coco_data['images'], desc="Filtering images")
                    if img['id'] in valid_image_ids]

    # 构建新的数据结构[7,8](@ref)
    new_coco = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "categories": [target_category],
        "images": valid_images,
        "annotations": valid_annotations
    }

    # 保存新JSON文件
    with open(output_json, 'w') as f:
        json.dump(new_coco, f, indent=2)
    print(f"Saved filtered {len(valid_images)} images and {len(valid_annotations)} annotations to {output_json}")


# 使用示例
filter_coco_by_class(
    original_json="/home/omnisky/data/ZHQ/data/m2sodai/m2sodai_rgb_coco/test_annotations_rgb.json",  # 原始标注文件路径
    target_class="ship",  # 要保留的类别名称
    output_json="filtered_ship_test.json"  # 新文件保存路径
)