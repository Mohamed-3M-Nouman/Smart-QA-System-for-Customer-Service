import os
import shutil


def reorganize_dataset():
    # 1. تحديد المسار القديم (الـ 7 فئات) والمسار الجديد (الـ 3 فئات)
    original_dataset_path = r"C:\Users\anew3\Desktop\Projects\Smart QA System for Customer Service\fer2013\versions\1"
    new_dataset_path = r"C:\Users\anew3\Desktop\Projects\Smart QA System for Customer Service\fer2013_3classes"

    # 2. خريطة التحويل (Mapping)
    category_mapping = {
        "happy": "Positive",
        "surprise": "Positive",  # يمكن نقلها لـ Positive إذا أردت
        "neutral": "Neutral",
        "angry": "Negative",
        "disgust": "Negative",
        "fear": "Negative",
        "sad": "Negative",
    }

    # 3. المرور على مجلدي التدريب والاختبار (train, test)
    for split in ["train", "test"]:
        original_split_path = os.path.join(original_dataset_path, split)
        new_split_path = os.path.join(new_dataset_path, split)

        # إنشاء المجلدات الثلاثة الرئيسية في المسار الجديد
        for new_category in ["Positive", "Neutral", "Negative"]:
            os.makedirs(os.path.join(new_split_path, new_category), exist_ok=True)

        print(f"Processing '{split}' folder...")

        # 4. قراءة المجلدات القديمة ونسخ الصور لأماكنها الجديدة
        for old_category in os.listdir(original_split_path):
            old_category_path = os.path.join(original_split_path, old_category)

            # التأكد أننا نتعامل مع مجلد
            if (
                os.path.isdir(old_category_path)
                and old_category.lower() in category_mapping
            ):
                # تحديد الوجهة الجديدة
                target_category = category_mapping[old_category.lower()]
                target_category_path = os.path.join(new_split_path, target_category)

                images = os.listdir(old_category_path)
                print(
                    f"  Copying {len(images)} images from '{old_category}' to '{target_category}'..."
                )

                for img_name in images:
                    src = os.path.join(old_category_path, img_name)
                    dst = os.path.join(target_category_path, img_name)
                    shutil.copy(src, dst)

    print("\nDataset successfully reorganized into 3 categories!")


if __name__ == "__main__":
    reorganize_dataset()
