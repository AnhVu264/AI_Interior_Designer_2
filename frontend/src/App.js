import React, { useState } from 'react';
import { FiUpload, FiHome, FiEdit, FiDownload, FiLoader, FiRefreshCw, FiSunset, FiTrash2, FiZap } from 'react-icons/fi';
import ImageUpload from './components/ImageUpload';
import StyleSelector from './components/StyleSelector';
import DesignResult from './components/DesignResult';
import Header from './components/Header';

function App() {
  const [uploadedImage, setUploadedImage] = useState(null);
  const [selectedStyle, setSelectedStyle] = useState('modern');
  const [isGenerating, setIsGenerating] = useState(false);
  const [resultImage, setResultImage] = useState(null);
  const [error, setError] = useState(null);
  const [mode, setMode] = useState('staging'); // 'staging', 'renovation', 'day_to_dusk', 'item_removal', 'image_enhancement'

  const handleImageUpload = (image) => {
    setUploadedImage(image);
    setError(null);
    setResultImage(null);
  };

  const handleStyleChange = (style) => {
    setSelectedStyle(style);
  };

  const handleModeChange = (newMode) => {
    setMode(newMode);
    setError(null);
    setResultImage(null);
  };

  const getModeInfo = () => {
    const modes = {
      staging: {
        name: 'Virtual Staging',
        description: 'Thiết kế nội thất cho phòng trống',
        icon: FiHome,
        endpoint: 'https://YOUR_USERNAME-ai-interior-designer.hf.space/api/generate-design'
      },
      renovation: {
        name: 'Virtual Renovation',
        description: 'Thay thế đồ đạc cũ bằng đồ mới',
        icon: FiRefreshCw,
        endpoint: 'https://YOUR_USERNAME-ai-interior-designer.hf.space/api/generate-renovation'
      },
      day_to_dusk: {
        name: 'Day to Dusk',
        description: 'Chuyển đổi ảnh từ ngày sang hoàng hôn',
        icon: FiSunset,
        endpoint: 'https://YOUR_USERNAME-ai-interior-designer.hf.space/api/day-to-dusk'
      },
      item_removal: {
        name: 'Item Removal',
        description: 'Xóa các vật thể khỏi ảnh',
        icon: FiTrash2,
        endpoint: 'https://YOUR_USERNAME-ai-interior-designer.hf.space/api/remove-items'
      },
      image_enhancement: {
        name: 'Image Enhancement',
        description: 'Tăng cường chất lượng ảnh',
        icon: FiZap,
        endpoint: 'https://YOUR_USERNAME-ai-interior-designer.hf.space/api/enhance-image'
      }
    };
    return modes[mode] || modes.staging;
  };

  const generateDesign = async () => {
    if (!uploadedImage) {
      setError('Vui lòng upload ảnh trước');
      return;
    }

    setIsGenerating(true);
    setError(null);

    try {
      const formData = new FormData();
      formData.append('image', uploadedImage.file);

      const uploadResponse = await fetch('https://YOUR_USERNAME-ai-interior-designer.hf.space/api/upload-room', {
        method: 'POST',
        body: formData,
      });

      if (!uploadResponse.ok) {
        throw new Error('Lỗi upload ảnh');
      }

      const uploadData = await uploadResponse.json();
      const modeInfo = getModeInfo();

      // Chuẩn bị request body
      let requestBody = {
        filename: uploadData.filename
      };

      // Thêm style cho các chức năng cần thiết
      if (['staging', 'renovation'].includes(mode)) {
        requestBody.style = selectedStyle;
      }

      // Thêm mask coordinates cho item removal
      if (mode === 'item_removal') {
        requestBody.mask_coordinates = [
          [100, 100, 200, 200] // Example coordinates, sẽ được thay thế bằng UI
        ];
      }

      const generateResponse = await fetch(modeInfo.endpoint, {
        method: 'POST',
        headers: {
          'Content-Type': 'application/json',
        },
        body: JSON.stringify(requestBody),
      });

      if (!generateResponse.ok) {
        throw new Error('Lỗi xử lý ảnh');
      }

      const generateData = await generateResponse.json();
      setResultImage(generateData.result_image);
    } catch (err) {
      setError(err.message);
    } finally {
      setIsGenerating(false);
    }
  };

  const modeInfo = getModeInfo();
  const ModeIcon = modeInfo.icon;

  return (
    <div className="min-h-screen bg-gradient-to-br from-primary-50 to-accent-50">
      <Header />
      
      <main className="container mx-auto px-4 py-8">
        <div className="max-w-6xl mx-auto">
          <div className="text-center mb-12">
            <h1 className="text-4xl md:text-6xl font-bold text-gray-900 mb-4">
              IDCN Interior Designer
            </h1>
            <p className="text-xl text-gray-600 max-w-2xl mx-auto">
              Thiết kế nội thất thông minh với AI. Hỗ trợ đa dạng chức năng chỉnh sửa ảnh.
            </p>
          </div>

          {/* Mode Selector */}
          <div className="card mb-8">
            <div className="flex items-center justify-center mb-4">
              <span className="text-lg font-medium text-gray-700">Chọn chức năng:</span>
            </div>
            <div className="grid grid-cols-2 md:grid-cols-5 gap-2">
              {[
                { id: 'staging', name: 'Virtual Staging', icon: FiHome },
                { id: 'renovation', name: 'Virtual Renovation', icon: FiRefreshCw },
                { id: 'day_to_dusk', name: 'Day to Dusk', icon: FiSunset },
                { id: 'item_removal', name: 'Item Removal', icon: FiTrash2 },
                { id: 'image_enhancement', name: 'Image Enhancement', icon: FiZap }
              ].map((modeOption) => {
                const Icon = modeOption.icon;
                return (
                  <button
                    key={modeOption.id}
                    onClick={() => handleModeChange(modeOption.id)}
                    className={`p-3 rounded-lg font-medium transition-colors text-sm ${
                      mode === modeOption.id
                        ? 'bg-primary-100 text-primary-700 border-2 border-primary-300'
                        : 'bg-gray-50 text-gray-600 hover:bg-gray-100 border-2 border-transparent'
                    }`}
                  >
                    <Icon className="w-5 h-5 mx-auto mb-1" />
                    <span className="block">{modeOption.name}</span>
                  </button>
                );
              })}
            </div>
            <div className="mt-4 text-center text-sm text-gray-600">
              {modeInfo.description}
            </div>
          </div>

          <div className="grid lg:grid-cols-2 gap-8">
            <div className="space-y-6">
              <div className="card">
                <div className="flex items-center mb-4">
                  <FiUpload className="w-6 h-6 text-primary-600 mr-3" />
                  <h2 className="text-2xl font-semibold text-gray-900">
                    Upload Ảnh
                  </h2>
                </div>
                <ImageUpload onImageUpload={handleImageUpload} />
                <div className="mt-4 text-sm text-gray-600">
                  {modeInfo.description}
                </div>
              </div>

              {['staging', 'renovation'].includes(mode) && (
                <div className="card">
                  <div className="flex items-center mb-4">
                    <FiEdit className="w-6 h-6 text-primary-600 mr-3" />
                    <h2 className="text-2xl font-semibold text-gray-900">Chọn Phong Cách</h2>
                  </div>
                  <StyleSelector 
                    selectedStyle={selectedStyle} 
                    onStyleChange={handleStyleChange} 
                  />
                </div>
              )}

              <button
                onClick={generateDesign}
                disabled={!uploadedImage || isGenerating}
                className={`w-full btn-primary flex items-center justify-center ${
                  (!uploadedImage || isGenerating) ? 'opacity-50 cursor-not-allowed' : ''
                }`}
              >
                {isGenerating ? (
                  <>
                    <FiLoader className="w-5 h-5 mr-2 animate-spin" />
                    Đang xử lý...
                  </>
                ) : (
                  <>
                    <ModeIcon className="w-5 h-5 mr-2" />
                    {modeInfo.name}
                  </>
                )}
              </button>

              {error && (
                <div className="bg-red-50 border border-red-200 rounded-lg p-4">
                  <p className="text-red-600">{error}</p>
                </div>
              )}
            </div>

            <div>
              <div className="card h-full">
                <div className="flex items-center mb-4">
                  <FiDownload className="w-6 h-6 text-primary-600 mr-3" />
                  <h2 className="text-2xl font-semibold text-gray-900">
                    Kết Quả
                  </h2>
                </div>
                <DesignResult 
                  resultImage={resultImage} 
                  isGenerating={isGenerating}
                  selectedStyle={selectedStyle}
                  mode={mode}
                />
              </div>
            </div>
          </div>
        </div>
      </main>
    </div>
  );
}

export default App; 