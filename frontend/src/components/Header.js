import React from 'react';
import { FiHome, FiGithub } from 'react-icons/fi';

const Header = () => {
  return (
    <header className="bg-white shadow-sm border-b border-gray-100">
      <div className="container mx-auto px-4 py-4">
        <div className="flex items-center justify-between">
          <div className="flex items-center space-x-3">
            <FiHome className="w-8 h-8 text-primary-600" />
            <h1 className="text-2xl font-bold text-gray-900">IDCN Designer</h1>
          </div>
          
          <nav className="flex items-center space-x-6">
            <a 
              href="#features" 
              className="text-gray-600 hover:text-primary-600 transition-colors"
            >
              Tính năng
            </a>
            <a 
              href="#about" 
              className="text-gray-600 hover:text-primary-600 transition-colors"
            >
              Giới thiệu
            </a>
            <a 
              href="https://github.com" 
              target="_blank" 
              rel="noopener noreferrer"
              className="text-gray-600 hover:text-primary-600 transition-colors"
            >
              <FiGithub className="w-5 h-5" />
            </a>
          </nav>
        </div>
      </div>
    </header>
  );
};

export default Header; 