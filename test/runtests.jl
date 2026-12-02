using CUDA
using cuDNN
using Darknet
using FileIO
using Flux: cpu
using ImageCore
using OrderedCollections: OrderedDict
using PrettyTables
using ReferenceTests
using Suppressor
using Test

using ObjectDetector

@testset "ObjectDetector" verbose=true begin
    include("prepare_image.jl")
    include("maintests.jl")
    include("trainingtests.jl")
    include("evaltests.jl")
    Sys.isapple() && Sys.ARCH === :aarch64 && include("metaltests.jl")
end
