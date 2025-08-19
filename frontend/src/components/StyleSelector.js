import React from 'react';
import { FiCheck } from 'react-icons/fi';

const StyleSelector = ({ selectedStyle, onStyleChange }) => {
  const styles = [
    {
      id: 'chinese',
      name: 'Chinese Style',
      description: 'Thiết kế Trung Hoa, truyền thống và tinh tế',
      color: 'from-blue-500 to-cyan-500',
      icon: '🏠'
    },
    {
      id: 'american',
      name: 'American Style',
      description: 'Thiết kế Mỹ, phóng khoáng và tiện nghi',
      color: 'from-amber-500 to-orange-500',
      icon: '🏛️'
    },
    {
      id: 'nordic',
      name: 'Nordic Style',
      description: 'Thiết kế Bắc Âu, tối giản và ấm áp',
      color: 'from-gray-400 to-gray-600',
      icon: '❄️'
    },
    {
      id: 'european',
      name: 'European Style',
      description: 'Thiết kế Châu Âu, sang trọng và thanh lịch',
      color: 'from-gray-600 to-gray-800',
      icon: '🏭'
    },
    {
      id: 'contemporary',
      name: 'Contemporary Style',
      description: 'Thiết kế đương đại, hiện đại và sáng tạo',
      color: 'from-yellow-400 to-amber-500',
      icon: '💎'
    }
  ];

  return (
    <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
      {styles.map((style) => (
        <div
          key={style.id}
          onClick={() => onStyleChange(style.id)}
          className={`relative cursor-pointer rounded-lg border-2 p-4 transition-all duration-200 ${
            selectedStyle === style.id
              ? 'border-primary-500 bg-primary-50 shadow-md'
              : 'border-gray-200 hover:border-primary-300 hover:bg-gray-50'
          }`}
        >
          {selectedStyle === style.id && (
            <div className="absolute top-2 right-2">
              <div className="bg-primary-500 text-white rounded-full p-1">
                <FiCheck className="w-3 h-3" />
              </div>
            </div>
          )}
          
          <div className="flex items-center space-x-3">
            <div className={`w-12 h-12 rounded-lg bg-gradient-to-r ${style.color} flex items-center justify-center text-white text-xl`}>
              {style.icon}
            </div>
            <div>
              <h3 className="font-semibold text-gray-900">{style.name}</h3>
              <p className="text-sm text-gray-600">{style.description}</p>
            </div>
          </div>
        </div>
      ))}
    </div>
  );
};

export default StyleSelector; 