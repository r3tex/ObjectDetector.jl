using Metal
import Flux

box(r, j) = NTuple{4,Float32}(r[1:4, j])

# Whether every detection in `ref` has a detection of the same class in `res` at
# almost the same place.
same_objects(ref, res) = size(ref, 2) == size(res, 2) && all(axes(ref, 2)) do j
    any(k -> res[end-1, k] == ref[end-1, j] && ObjectDetector.box_iou(box(ref, j), box(res, k)) > 0.95, axes(res, 2))
end

@testset "Metal" begin
    if !Metal.functional()
        @info "Skipping Metal tests: no functional Metal device"
    else
        img = load(joinpath(@__DIR__, "images", "dog-cycle-car.png"))
        @testset "$modelname" for modelname in ("v3_tiny_416_COCO", "v4_tiny_416_COCO", "v7_tiny_416_COCO")
            yolomod = getproperty(YOLO, Symbol(modelname))(silent = true, use_gpu = false)
            batch = emptybatch(yolomod)
            batch[:, :, :, 1], _ = prepare_image(img, yolomod)
            ref = yolomod(batch, detect_thresh = 0.5, overlap_thresh = 0.5)
            @test size(ref, 2) > 0

            res32 = ObjectDetector.metal(yolomod; precision = Float32)(batch, detect_thresh = 0.5, overlap_thresh = 0.5)
            @test size(res32) == size(ref) && maximum(abs, res32 - ref) < 1e-4

            res16 = ObjectDetector.metal(yolomod)(batch, detect_thresh = 0.5, overlap_thresh = 0.5)
            @test same_objects(ref, res16)

            @test_throws ArgumentError ObjectDetector.metal(yolomod; precision = Float64)
        end

        # Random weights, to cover shortcuts, mish, swish and batches of more than one
        # without downloads.
        MetalExt = Base.get_extension(ObjectDetector, :MetalExt)
        @testset "heads of $cfgfile" for cfgfile in ("yolov4.cfg", "yolov4-csp-x-swish.cfg")
            yolomod = YOLO.Yolo(joinpath(YOLO.models_dir(), cfgfile), nothing, 2; silent = true, use_gpu = false, disallow_bumper = true,
                                cfgchanges = [(:net, 1, :width, 160), (:net, 1, :height, 160)])
            # Dummy weights overflow to Inf in deep models, so scale them to keep activations finite.
            for c in Flux.modules(yolomod.chain)
                c isa Flux.Conv || continue
                c.weight .= randn(Float32, size(c.weight)) ./ sqrt(Float32(prod(size(c.weight)[1:3])))
                c.bias .= 0
            end
            batch = rand(Float32, size(emptybatch(yolomod)))
            YOLO.forward!(yolomod, batch)
            ref = [copy(yolomod.W[out[:idx]]) for out in yolomod.out]
            MetalExt.forward!(ObjectDetector.metal(yolomod; precision = Float32), batch)
            @test all(zip(ref, yolomod.out)) do (r, out)
                r ≈ yolomod.W[out[:idx]]
            end
        end
    end
end
