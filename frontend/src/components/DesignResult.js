import React from 'react';
import { FiDownload, FiImage, FiLoader } from 'react-icons/fi';

const DesignResult = ({ resultImage, isGenerating, selectedStyle, mode = 'staging' }) => {
  const handleDownload = () => {
    if (resultImage) {
      const link = document.createElement('a');
      link.href = `data:image/jpeg;base64,${resultImage}`;
      const modeText = getModeText().replace(/\s+/g, '-').toLowerCase();
      link.download = `${modeText}-${selectedStyle || 'result'}-${Date.now()}.jpg`;
      link.click();
    }
  };

  const getModeText = () => {
    const modeTexts = {
      staging: 'virtual-staging',
      renovation: 'virtual-renovation',
      day_to_dusk: 'day-to-dusk',
      item_removal: 'item-removal',
      image_enhancement: 'image-enhancement'
    };
    return modeTexts[mode] || 'result';
  };

  const getModeDescription = () => {
    const descriptions = {
      staging: 'AI đang phân tích căn phòng và tạo thiết kế theo phong cách',
      renovation: 'AI đang phân tích đồ đạc cũ và tạo thiết kế mới theo phong cách',
      day_to_dusk: 'AI đang chuyển đổi ảnh từ ngày sang hoàng hôn',
      item_removal: 'AI đang xóa các vật thể khỏi ảnh',
      image_enhancement: 'AI đang tăng cường chất lượng ảnh'
    };
    return descriptions[mode] || 'AI đang xử lý ảnh';
  };

  const getSuccessMessage = () => {
    const messages = {
      staging: `Thiết kế nội thất theo phong cách ${selectedStyle} đã được tạo thành công.`,
      renovation: `Virtual renovation theo phong cách ${selectedStyle} đã được tạo thành công.`,
      day_to_dusk: 'Chuyển đổi từ ngày sang hoàng hôn đã hoàn thành thành công.',
      item_removal: 'Các vật thể đã được xóa khỏi ảnh thành công.',
      image_enhancement: 'Chất lượng ảnh đã được tăng cường thành công.'
    };
    return messages[mode] || 'Xử lý ảnh đã hoàn thành thành công.';
  };

  const getModeDisplayName = () => {
    const names = {
      staging: 'virtual staging',
      renovation: 'virtual renovation',
      day_to_dusk: 'day to dusk',
      item_removal: 'item removal',
      image_enhancement: 'image enhancement'
    };
    return names[mode] || 'xử lý ảnh';
  };

  if (isGenerating) {
    return (
      <div className="flex flex-col items-center justify-center h-64 text-center">
        <div className="relative">
          <FiLoader className="w-16 h-16 text-primary-500 animate-spin mx-auto mb-4" />
          <div className="absolute inset-0 flex items-center justify-center">
            <div className="w-8 h-8 bg-white rounded-full"></div>
          </div>
        </div>
        <h3 className="text-lg font-semibold text-gray-900 mb-2">
          Đang tạo {getModeDisplayName()}...
        </h3>
        <p className="text-gray-600 max-w-sm">
          {getModeDescription()} {selectedStyle || ''}
        </p>
        <div className="mt-4 flex space-x-2">
          <div className="w-2 h-2 bg-primary-500 rounded-full animate-bounce"></div>
          <div className="w-2 h-2 bg-primary-500 rounded-full animate-bounce" style={{ animationDelay: '0.1s' }}></div>
          <div className="w-2 h-2 bg-primary-500 rounded-full animate-bounce" style={{ animationDelay: '0.2s' }}></div>
        </div>
      </div>
    );
  }

  if (!resultImage) {
    return (
      <div className="flex flex-col items-center justify-center h-64 text-center">
        <FiImage className="w-16 h-16 text-gray-300 mx-auto mb-4" />
        <h3 className="text-lg font-semibold text-gray-900 mb-2">
          Chưa có {getModeDisplayName()}
        </h3>
        <p className="text-gray-600 max-w-sm">
          Upload ảnh và chọn chức năng để bắt đầu xử lý
        </p>
      </div>
    );
  }

  return (
    <div className="space-y-4">
      <div className="relative group">
        <img
          src={`data:image/jpeg;base64,${resultImage}`}
          alt={`${getModeDisplayName()} result`}
          className="w-full h-auto rounded-lg shadow-lg"
        />
        <div className="absolute inset-0 bg-black bg-opacity-0 group-hover:bg-opacity-20 transition-all duration-200 rounded-lg flex items-center justify-center">
          <button
            onClick={handleDownload}
            className="opacity-0 group-hover:opacity-100 bg-white text-gray-900 px-4 py-2 rounded-lg shadow-lg flex items-center space-x-2 transition-all duration-200 hover:bg-gray-100"
          >
            <FiDownload className="w-4 h-4" />
            <span>Tải xuống</span>
          </button>
        </div>
      </div>
      
      <div className="bg-green-50 border border-green-200 rounded-lg p-4">
        <h4 className="font-semibold text-green-800 mb-2">
          ✅ {getModeDisplayName().charAt(0).toUpperCase() + getModeDisplayName().slice(1)} hoàn thành!
        </h4>
        <p className="text-green-700 text-sm">
          {getSuccessMessage()}
        </p>
      </div>
      
      <div className="flex space-x-2">
        <button
          onClick={handleDownload}
          className="flex-1 btn-primary flex items-center justify-center"
        >
          <FiDownload className="w-4 h-4 mr-2" />
          Tải xuống
        </button>
      </div>
    </div>
  );
};

export default DesignResult; 