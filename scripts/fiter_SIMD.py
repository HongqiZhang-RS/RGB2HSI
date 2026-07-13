import json
import os
from collections import defaultdict

def filter_and_merge_coco(
    input_json_path: str,
    output_json_path: str,
    keep_names=("car", "boat", "long vehicle", "bus", "truck", "van"),
    merged_name="long vehicle",
    final_names=("car", "boat", "long vehicle"),
):
    # 1. 读取原始 COCO JSON
    with open(input_json_path, 'r') as f:
        coco = json.load(f)

    # 2. 原始类别映射：name -> original id
    orig_cat_name2id = {c['name']: c['id'] for c in coco.get('categories', [])}

    # 3. 构造要保留的原始 cat_id 列表，以及从原始 id 到新的 id 的映射
    #    bus/truck/van/long vehicle -> new "long vehicle" id later
    keep_set = set(keep_names)
    orig_to_new = {}
    # 给 final_names 依次分配新的 id（1,2,3,...）
    new_cat = []
    for new_id, name in enumerate(final_names, start=1):
        new_cat.append({"id": new_id, "name": name})
    # 填充映射
    for orig_name, orig_id in orig_cat_name2id.items():
        if orig_name not in keep_set:
            continue
        if orig_name in ("bus", "truck", "van", "long vehicle"):
            # 都映射到 merged_name
            new_id = next(c["id"] for c in new_cat if c["name"] == merged_name)
        else:
            # car 或 boat
            new_id = next(c["id"] for c in new_cat if c["name"] == orig_name)
        orig_to_new[orig_id] = new_id

    # 4. 过滤并重写 annotations
    new_anns = []
    used_img_ids = set()
    for ann in coco.get('annotations', []):
        orig_id = ann['category_id']
        if orig_id not in orig_to_new:
            continue
        new_ann = ann.copy()
        new_ann['category_id'] = orig_to_new[orig_id]
        new_anns.append(new_ann)
        used_img_ids.add(new_ann['image_id'])

    # 5. 过滤 images，只保留有标注的
    new_imgs = [img for img in coco.get('images', []) if img['id'] in used_img_ids]

    # 6. 组装新的 COCO 结构
    new_coco = {
        "info": coco.get("info", {}),
        "licenses": coco.get("licenses", []),
        "images": new_imgs,
        "annotations": new_anns,
        "categories": new_cat
    }

    # 7. 保存到输出文件
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w') as f:
        json.dump(new_coco, f, indent=2)
    print(f"✅ Saved filtered COCO JSON to {output_json_path}")
    print(f"   - Images: {len(new_imgs)}")
    print(f"   - Annotations: {len(new_anns)}")
    print(f"   - Categories: {len(new_cat)} ({final_names})")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="Filter a COCO JSON to only car/boat/long-vehicle and merge certain classes"
    )
    parser.add_argument(
        "input_json", help="Path to original COCO JSON file"
    )
    parser.add_argument(
        "output_json", help="Path where to save the new COCO JSON"
    )
    args = parser.parse_args()

    filter_and_merge_coco(args.input_json, args.output_json)
