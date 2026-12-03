cmake_minimum_required(VERSION 3.22.1)
project(standdetir LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Colle Android fournie par le NDK
add_library(native_app_glue STATIC
    ${ANDROID_NDK}/sources/android/native_app_glue/android_native_app_glue.c)
target_include_directories(native_app_glue PUBLIC
    ${ANDROID_NDK}/sources/android/native_app_glue)

# Chargeur OpenXR de Khronos (fourni par la dépendance Maven, via prefab)
find_package(OpenXR REQUIRED CONFIG)

add_library(standdetir SHARED main.cpp)
target_compile_options(standdetir PRIVATE -O2 -Wall -Wno-unused-variable -Wno-unused-function)
set_target_properties(standdetir PROPERTIES LINK_FLAGS "-u ANativeActivity_onCreate")
target_link_libraries(standdetir
    native_app_glue
    OpenXR::openxr_loader
    android log EGL GLESv3 aaudio)
