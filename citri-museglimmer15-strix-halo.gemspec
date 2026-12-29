ext = 'ext/citri/engine/museglimmer15/strixhalo'

Gem::Specification.new do |s|
  s.name = 'citri-museglimmer15-strix-halo'
  s.version = '0.4.2'
  s.summary = 'Citri engine for Muse Glimmer 1.5 on Strix Halo (Vulkan, RDNA 3.5)'
  s.description = 'Installing builds the engine: it fetches the pinned llama.cpp commit and needs Git, CMake, ' \
                  'C and C++ compilers with OpenMP, Vulkan headers and loader, and glslc.'
  s.authors = ['Hiroshi Takekawa']
  s.license = 'MIT'
  s.homepage = 'https://github.com/sina-ht/citri-museglimmer15-strix-halo'
  s.metadata = {'source_code_uri' => 'https://github.com/sina-ht/citri-museglimmer15-strix-halo'}
  s.required_ruby_version = '>= 3.2'
  raise "Run rake gem to pin the submodules in #{ext}/submodules.pin" unless File.file?("#{ext}/submodules.pin")
  s.files = Dir['lib/**/*.rb', "#{ext}/**/*", 'shaders/**/*', 'src/**/*', 'Rakefile', 'LICENSE', 'README.md']
  s.extensions = ["#{ext}/extconf.rb"]
  s.add_dependency 'citri', '~> 0.2', '>= 0.2.1'
  # gem install runs rake compile.
  s.add_dependency 'rake', '~> 13.0'
end
