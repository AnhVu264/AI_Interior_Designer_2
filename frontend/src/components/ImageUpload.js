import React, { useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { FiUpload, FiImage, FiX } from 'react-icons/fi';

const ImageUpload = ({ onImageUpload }) => {
  const onDrop = useCallback((acceptedFiles) => {
    const file = acceptedFiles[0];
    if (file) {
      const imageData = {
        file: file,
        preview: URL.createObjectURL(file)
      };
      onImageUpload(imageData);
    }
  }, [onImageUpload]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/*': ['.jpeg', '.jpg', '.png', '.gif']
    },
    multiple: false
  });

  return (
    <div className="space-y-4">
      <div
        {...getRootProps()}
        className={`border-2 border-dashed rounded-lg p-8 text-center cursor-pointer transition-colors ${
          isDragActive
            ? 'border-primary-400 bg-primary-50'
            : 'border-gray-300 hover:border-primary-400 hover:bg-gray-50'
        }`}
      >
        <input {...getInputProps()} />
        <FiUpload className="w-12 h-12 text-gray-400 mx-auto mb-4" />
        {isDragActive ? (
          <p className="text-primary-600 font-medium">Thả ảnh vào đây...</p>
        ) : (
          <div>
            <p className="text-gray-600 mb-2">
              Kéo thả ảnh căn phòng vào đây, hoặc <span className="text-primary-600 font-medium">click để chọn</span>
            </p>
            <p className="text-sm text-gray-500">
              Hỗ trợ: JPG, PNG, GIF (Tối đa 10MB)
            </p>
          </div>
        )}
      </div>

      <div className="text-sm text-gray-600">
        <h4 className="font-medium mb-2">Lưu ý:</h4>
        <ul className="space-y-1 text-gray-500">
          <li>• Ảnh nên có góc nhìn rõ ràng của căn phòng</li>
          <li>• Đảm bảo ánh sáng đủ sáng để AI nhận diện tốt</li>
          <li>• Kích thước ảnh tối thiểu 512x512 pixels</li>
        </ul>
      </div>
    </div>
  );
};

export default ImageUpload; 