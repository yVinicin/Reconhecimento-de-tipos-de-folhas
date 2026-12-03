cmake_minimum_required(VERSION 3.16)
project(detectar_folhas LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# SDK local: src/opencv/build (irmão de src/cpp/)
# Pode sobrescrever com -DOpenCV_DIR=...
get_filename_component(_LOCAL_OPENCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../opencv/build" ABSOLUTE)
if(NOT OpenCV_DIR AND EXISTS "${_LOCAL_OPENCV_DIR}/OpenCVConfig.cmake")
    set(OpenCV_DIR "${_LOCAL_OPENCV_DIR}" CACHE PATH "Diretório com OpenCVConfig.cmake" FORCE)
    message(STATUS "OpenCV_DIR auto: ${OpenCV_DIR}")
endif()

# Pacote oficial Windows (vc16) usa opencv_world — COMPONENTS ainda funcionam
find_package(OpenCV REQUIRED COMPONENTS core imgproc imgcodecs dnn highgui)

add_executable(detectar_folhas
    main.cpp
    folha_segmentacao.cpp
)

target_include_directories(detectar_folhas PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${OpenCV_INCLUDE_DIRS}
)
target_link_libraries(detectar_folhas PRIVATE ${OpenCV_LIBS})

# Dialogo de arquivo (exibição via OpenCV highgui)
if(WIN32)
    target_link_libraries(detectar_folhas PRIVATE comdlg32)
endif()

message(STATUS "OpenCV ${OpenCV_VERSION} em ${OpenCV_DIR}")

# Destino conveniente: copiar o .exe (e DLLs) para src/ após o build
get_filename_component(SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

if(WIN32)
    if(CMAKE_SIZEOF_VOID_P EQUAL 8)
        set(_OPENCV_BIN "${OpenCV_DIR}/x64/vc16/bin")
    else()
        set(_OPENCV_BIN "${OpenCV_DIR}/x86/vc16/bin")
    endif()

    add_custom_command(TARGET detectar_folhas POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:detectar_folhas>
            "${SRC_DIR}/$<TARGET_FILE_NAME:detectar_folhas>"
        COMMENT "Copiando detectar_folhas.exe para src/"
    )

    if(EXISTS "${_OPENCV_BIN}/opencv_world4140.dll")
        add_custom_command(TARGET detectar_folhas POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_OPENCV_BIN}/opencv_world4140.dll"
                $<TARGET_FILE_DIR:detectar_folhas>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_OPENCV_BIN}/opencv_world4140d.dll"
                $<TARGET_FILE_DIR:detectar_folhas>
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_OPENCV_BIN}/opencv_world4140.dll"
                "${SRC_DIR}/opencv_world4140.dll"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "${_OPENCV_BIN}/opencv_world4140d.dll"
                "${SRC_DIR}/opencv_world4140d.dll"
            COMMENT "Copiando DLLs OpenCV para build/ e src/"
        )
    endif()
else()
    add_custom_command(TARGET detectar_folhas POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different
            $<TARGET_FILE:detectar_folhas>
            "${SRC_DIR}/$<TARGET_FILE_NAME:detectar_folhas>"
        COMMENT "Copiando detectar_folhas para src/"
    )
endif()
