add_executable(ml_compiler main.cpp)
find_package(ZLIB REQUIRED)
target_include_directories(ml_compiler PRIVATE
	${CMAKE_CURRENT_SOURCE_DIR}/../../rP4-compiler)
target_link_libraries(ml_compiler PRIVATE ZLIB::ZLIB)
