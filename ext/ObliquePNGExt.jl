# PNG picture-to-grid extension, loaded automatically when a driver runs
# 'using PNGFiles'.
module ObliquePNGExt

using Oblique, PNGFiles

function classifyColor(rgb)
  # Classify each pixel as one of eight colours in the range [0,1].
  r, g, b = rgb
  if all(rgb .> 0.5)
    return :white
  elseif r > 0.5 && g < 0.5 && b < 0.5
    return :red
  elseif r < 0.5 && g > 0.5 && b < 0.5
    return :green
  elseif r < 0.5 && g < 0.5 && b > 0.5
    return :blue
  elseif r > 0.5 && g > 0.5 && b < 0.5
    return :yellow
  elseif r > 0.5 && g < 0.5 && b > 0.5
    return :magenta
  elseif r < 0.5 && g > 0.5 && b > 0.5
    return :cyan
  else
    return :black
  end
end

function Oblique.pictureToGrid(filename::AbstractString)
  img = PNGFiles.load(filename)
  nRows, nCols = size(img)   # image indexing: [row, col] = [y from top, x]
  nx, ny = nCols, nRows

  markers2D = fill(:none, nx, ny)
  colors    = Symbol[]

  for row = 1:nRows, col = 1:nCols
    px  = img[row, col]
    rgb = (Float64(px.r), Float64(px.g), Float64(px.b))
    mrk = classifyColor(rgb)

    if mrk == :black
      # Interior cell.
      continue
    elseif !(mrk in colors)
      push!(colors, mrk)
    end

    i = col
    j = nRows - row + 1   # flip image vertically: row 1 (top) -> highest grid j
    markers2D[i, j] = mrk
  end

  println("Colors found: ", colors)

  # Interior cells must not touch the edge of the picture.
  if any(==(:none), markers2D[1, :])   || any(==(:none), markers2D[end, :]) ||
     any(==(:none), markers2D[:, 1])   || any(==(:none), markers2D[:, end])
    error("pictureToGrid: interior (black) pixels found touching the image edge in " *
          "\"$filename\" -- the picture needs a border of boundary-colored pixels " *
          "all around the shape.")
  end

  return (markers2D=markers2D, colors=colors, N=[nx, ny])
end

end
