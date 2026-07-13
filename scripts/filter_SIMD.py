
import json


def filter_and_rename_categories(input_json_path, output_json_path, keep_categories):
    # 读取原始的 COCO 格式 JSON 文件
    with open(input_json_path, 'r') as f:
        data = json.load(f)

    # 获取原始类别列表
    original_categories = data['categories']

    # 创建一个映射，原始类别名称 -> 新类别ID
    category_name_to_new_id = {}
    new_categories = []
    new_category_id = 0

    for category in original_categories:
        if category['name'] in keep_categories:
            category_name_to_new_id[category['name']] = new_category_id
            new_categories.append({
                'id': new_category_id,
                'name': category['name'],
                'supercategory': category.get('supercategory', '')
            })
            new_category_id += 1

    # 更新annotations的类别ID
    new_annotations = []
    for annotation in data['annotations']:
        original_category_id = annotation['category_id']
        # 找到原类别ID对应的类别名称
        category_name = next(
            (cat['name'] for cat in original_categories if cat['id'] == original_category_id),
            None
        )
        # 如果该类别在保留类别列表中，就重新编码
        if category_name in category_name_to_new_id:
            annotation['category_id'] = category_name_to_new_id[category_name]
            new_annotations.append(annotation)

    # 将过滤后的类别和注释更新回原始数据结构
    data['categories'] = new_categories
    data['annotations'] = new_annotations

    # 保存为新的 COCO 格式 JSON 文件
    with open(output_json_path, 'w') as f:
        json.dump(data, f, indent=4)


# 使用该函数
input_json_path = "/sda/zhq/data/SIMD/coco/SIMD_annotations_val.json"  # 输入原始的COCO JSON文件路径
output_json_path = "/sda/zhq/data/SIMD/coco/SIMD_annotations_val_filterd.json"  # 输出新的COCO JSON文件路径
keep_categories = ["car", "long vehicle", "boat"]  # 需要保留的类别名称

filter_and_rename_categories(input_json_path, output_json_path, keep_categories)
