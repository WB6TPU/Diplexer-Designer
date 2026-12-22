A diplexer splits one signal path into two frequency bands: everything below the crossover
frequency goes to one port, everything above it to another. This program designs the classic
lumped-element version—an LC low-pass filter and an LC high-pass filter joined at a common
port—and then analyses the complete three-port network exactly. It also designs the
band-pass / band-stop duplexer: a band-pass filter and its complementary band-stop filter
from a common port, which separates one band (f1to f2) from everything above and below it, 
and the band-pass / band-pass duplexer: two band-pass filters, each specified on its own, that 
send two separate bands to two ports.